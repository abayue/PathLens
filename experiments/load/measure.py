'''Run the original single-core controlled load measurement.'''
import gzip
import multiprocessing as mp
import os
from pathlib import Path
import resource
from time import perf_counter_ns, sleep

import numpy as np

from io_helpers import read_json, save_json, write_csv
from inputs import CASE, COHORTS, CPU, DATASET as DATA, PRODUCER_CPU, legacy, new_detector

WINDOW_SECONDS = 60
CAPACITY = 65536


def latency_fields(values):
    if not len(values):
        return dict(p50_ms=None,p95_ms=None,p99_ms=None)
    q50,q95,q99=np.percentile(values,[50,95,99])/1_000_000
    return dict(p50_ms=float(q50),p95_ms=float(q95),p99_ms=float(q99))


def process_stats(pid):
    try:
        tail=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        ticks=int(tail[11])+int(tail[12])
        pages=int(tail[21])
        return ticks, pages*os.sysconf('SC_PAGE_SIZE')/1024**2
    except (OSError, ValueError, IndexError):
        return None


def select_input():
    metadata = read_json(DATA/f'{CASE}.json')
    counts = metadata['per_second_records']
    width = WINDOW_SECONDS
    offset = max(range(len(counts)-width+1),key=lambda i:sum(counts[i:i+width]))
    first = metadata['earliest_second']+offset
    last = first+width
    rows=[]
    with gzip.open(DATA/f'{CASE}.tsv.gz','rb') as source:
        for line in source:
            second=int(float(line.split(b'\t',1)[0]))
            if first<=second<last:
                rows.append(line)
            elif second>=last:
                break
    assert len(rows)==sum(counts[offset:offset+width]) and rows
    typical=max(1,round(metadata['median_input_per_second']))
    peak=metadata['peak_input_per_second']
    rates=dict(typical=typical, historical_peak=peak, twice_peak=2*peak)
    details=dict(case=CASE, window_start_utc_epoch=first, window_end_utc_epoch=last,
                 input_sequence_announcements=len(rows), rates=rates, controlled_seconds=WINDOW_SECONDS,
                 queue_capacity=CAPACITY, detector_cpu=CPU, producer_cpu=PRODUCER_CPU,
                 selection='busiest contiguous historical minute in the largest paper cohort',
                 repeat_policy='cycle the same recorded sequence when a controlled rate requires more rows',
                 overload_policy='drop only new arrivals when the queue is full, then drain accepted announcements')
    return rows,details


def produce(rate, begin, end, queue_ids, arrivals, written, consumed, attempted, dropped, done, ready):
    os.sched_setaffinity(0,{PRODUCER_CPU})
    count=0
    try:
        while (now:=perf_counter_ns())<end:
            due=max(0, min((end-begin)*rate//1_000_000_000, (now-begin)*rate//1_000_000_000))
            if due<=count:
                sleep(0.0002)
                continue
            next_index=written.value
            admitted=min(due-count,CAPACITY-(next_index-consumed.value))
            for i in range(admitted):
                slot=(next_index+i)%CAPACITY
                queue_ids[slot]=count+i
                arrivals[slot]=perf_counter_ns()
            if admitted:
                written.value=next_index+admitted
                ready.set()
            dropped.value+=due-count-admitted
            count=due
            attempted.value=count
    finally:
        done.set()
        ready.set()


def test(method, level, rate, rows, seconds):
    detector=new_detector(CASE,method)
    reference=(COHORTS/CASE/f'{legacy(method)}.baseline.flags').read_bytes()
    ctx=mp.get_context('fork')
    queue_ids=ctx.RawArray('Q',CAPACITY)
    arrivals=ctx.RawArray('Q',CAPACITY)
    written,consumed,attempted,dropped=[ctx.Value('Q',0,lock=False) for _ in range(4)]
    done,ready=ctx.Event(),ctx.Event()
    begin=perf_counter_ns()+400_000_000
    stop=begin+seconds*1_000_000_000
    producer=ctx.Process(target=produce,args=(rate,begin,stop,queue_ids,arrivals,written,consumed,attempted,dropped,done,ready))
    producer.start()
    elapsed_samples=[]
    delays=[]
    counter=observed_alerts=true_alerts=labeled_processed=completed_in_window=0
    bad=0
    initial=process_stats(os.getpid())
    last_ns,last_ticks,last_written,last_done=begin,initial[0],0,0
    end=begin
    alert_path=RESULTS/'load'/f'{level}__{method}.alerts'
    try:
        with alert_path.open('wb',buffering=0) as output:
            while not done.is_set() or counter < written.value:
                if counter < written.value:
                    slot=counter%CAPACITY
                    record,arrival=queue_ids[slot],arrivals[slot]
                    row=rows[record%len(rows)]
                    flag,ix,truth=detector(row)
                    if flag:
                        output.write(record.to_bytes(8,'little'))
                    end=perf_counter_ns()
                    bad+=flag != bool(reference[int(ix)])
                    positive=truth==b'1'
                    labeled_processed+=positive
                    observed_alerts+=flag
                    true_alerts+=flag and positive
                    if end<=stop:
                        completed_in_window+=1
                        if flag and positive:
                            delays.append(end-arrival)
                    counter+=1
                    consumed.value=counter
                else:
                    ready.clear()
                    if counter>=written.value and not done.is_set():
                        ready.wait(timeout=.02)
                    end=perf_counter_ns()
                if end-last_ns>=1_000_000_000 and end<=stop:
                    usage,rss=process_stats(os.getpid())
                    duration=(end-last_ns)/1e9
                    elapsed_samples.append(dict(case=CASE,method=method,level=level,run_seconds=(end-begin)/1e9,
                       attempted_per_second=(attempted.value-last_written)/duration, completed_per_second=(counter-last_done)/duration,
                       queue_depth=max(0,written.value-counter),cumulative_dropped=dropped.value,
                       cpu_percent=100*(usage-last_ticks)/os.sysconf('SC_CLK_TCK')/duration,rss_mib=rss))
                    last_ns,last_ticks,last_written,last_done=end,usage,attempted.value,counter
    finally:
        producer.join(timeout=5)
    assert producer.exitcode==0 and bad==0 and counter==written.value and attempted.value==written.value+dropped.value
    actual_alerts=alert_path.stat().st_size//8
    assert actual_alerts==observed_alerts
    peak=max((r['queue_depth'] for r in elapsed_samples),default=0)
    result=dict(case=CASE,method=method,level=level,target_announcements_per_second=rate,seconds=seconds,
        planned=rate*seconds,arrivals_attempted=attempted.value,actual_input_per_second=attempted.value/seconds,
        accepted=written.value,completed_in_window=completed_in_window,actual_output_per_second=completed_in_window/seconds,
        dropped=dropped.value,peak_sampled_queue=peak,backlog_at_deadline=written.value-completed_in_window,
        drain_seconds=max(0,(end-stop)/1e9),labeled_announcements_processed=labeled_processed,
        true_alerts_processed=true_alerts,labeled_alert_latency_samples=len(delays),**latency_fields(delays),
        mean_detector_cpu_percent=sum(r['cpu_percent'] for r in elapsed_samples)/len(elapsed_samples) if elapsed_samples else None,
        process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        parity_mismatches=bad)
    if elapsed_samples:
        write_csv(RESULTS/'load'/f'{level}__{method}_resources.csv',elapsed_samples)
    save_json(RESULTS/'load'/f'{level}__{method}.json',result)
    print(f'{method} {level} target={rate} output={completed_in_window/seconds:.0f} dropped={dropped.value} backlog={result["backlog_at_deadline"]} parity=0',flush=True)


