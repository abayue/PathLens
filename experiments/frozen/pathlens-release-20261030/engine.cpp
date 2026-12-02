#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <vector>
#include <array>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <cstdint>
namespace py=pybind11;using Path=std::vector<uint32_t>;
static uint64_t key(uint32_t a,uint32_t b){return (uint64_t(a)<<32)|b;}
static uint64_t mix(uint64_t v){v^=v>>30;v*=0xbf58476d1ce4e5b9ULL;v^=v>>27;v*=0x94d049bb133111ebULL;return v^(v>>31);}
struct Entry{uint64_t key=0;double down=0,up=0;};
struct Config{std::array<double,9>p;explicit Config(const std::vector<double>&v){if(v.size()!=9)throw std::runtime_error("Config must have 9 values");std::copy(v.begin(),v.end(),p.begin());}};
struct FlatEngine{
 std::vector<Entry> table;size_t mask=0,edges=0;
 explicit FlatEngine(const std::string& file){std::ifstream f(file);if(!f)throw std::runtime_error("Missing probability input");std::vector<Entry>raw;std::string s;while(std::getline(f,s)){if(s.empty()||s[0]=='#')continue;std::replace(s.begin(),s.end(),'|',' ');std::istringstream ss(s);uint32_t a,b;double d,p,u;if(!(ss>>a>>b>>d>>p>>u))continue;if(key(a,b)==0)throw std::runtime_error("Zero key in probability table");raw.push_back({key(a,b),d,u});if(a!=b)raw.push_back({key(b,a),u,d});}
  size_t n=8;while(n<raw.size()*1.4)n<<=1;table.resize(n);mask=n-1;for(auto&e:raw){size_t i=mix(e.key)&mask;while(table[i].key&&table[i].key!=e.key)i=(i+1)&mask;if(!table[i].key)edges++;table[i]=e;}}
 const Entry* find(uint64_t k)const{if(!k)return nullptr;size_t i=mix(k)&mask;while(table[i].key){if(table[i].key==k)return &table[i];i=(i+1)&mask;}return nullptr;}

 std::vector<int> left,right,feature;
 std::vector<double> threshold,value;
 void set_tree(const std::vector<int>&l,const std::vector<int>&r,const std::vector<int>&f,const std::vector<double>&t,const std::vector<double>&v){
  if(l.empty()||l.size()!=r.size()||l.size()!=f.size()||l.size()!=t.size()||l.size()!=v.size())throw std::runtime_error("Invalid tree");
  for(size_t i=0;i<l.size();i++)if(l[i]>=0&&(size_t(l[i])>=l.size()||r[i]<0||size_t(r[i])>=l.size()||f[i]<0||f[i]>=15))throw std::runtime_error("Invalid tree node");
  left=l;right=r;feature=f;threshold=t;value=v;
 }
 std::array<double,15> score(const uint32_t*p,size_t len,double early_anchor=0)const{
  double q=1,prev=1,k=0,u=0,adj=1,adjprev=1,minconf=1,sumconf=0,uncertain=0,risk=0,viol=0,localn=0,worst=0;
  double wu=1,wp=0,wd=0;bool prior=false,first=false,last=false;
  size_t n=len?len-1:0;
  for(size_t i=1;i<len;i++){
   auto e=find(key(p[i-1],p[i]));bool known=e!=nullptr;
   if(i==1)first=known;if(i==n)last=known;
   if(known){
    double d=e->down,up=e->up,peer=std::max(0.,1-d-up);
    double local=d+prev-d*prev;if(local<q){q=local;worst=double(i)/std::max(size_t(1),n);}prev=up;k++;
    if(q<early_anchor){std::array<double,15>out{};out[0]=q;return out;}
    double conf=std::max({d,up,peer});minconf=std::min(minconf,conf);sumconf+=conf;uncertain+=(conf<.7);
    if(prior){double a=d+adjprev-d*adjprev;adj=std::min(adj,a);risk+=1-a;viol+=(a<.35);localn++;}
    adjprev=up;
    double nu=wu*up,np=wu*peer,nd=(wu+wp+wd)*d;wu=nu;wp=np;wd=nd;
   }else u++;
   prior=known;
  }
  return{q,adj,double(n),k,u,minconf,sumconf/std::max(1.,k),uncertain/std::max(1.,k),risk/std::max(1.,localn),viol/std::max(1.,localn),localn/std::max(1.,double(n)-1),std::clamp(wu+wp+wd,0.,1.),worst,double(first),double(last)};
 }
 double tree_score(const std::array<double,15>&x)const{
  if(left.empty())throw std::runtime_error("Tree not configured");
  int node=0;size_t steps=0;
  while(left[node]>=0){if(++steps>left.size())throw std::runtime_error("Cyclic tree");node=float(x[feature[node]])<=threshold[node]?left[node]:right[node];}
  return value[node];
 }
 bool detect(const uint32_t*path,size_t len,const Config&c,bool early)const{
  const auto&p=c.p;double n=double(len?len-1:0);
  double strong=(p[7]>0&&n>=p[7])?std::max(p[5],p[6]):p[5];
  auto x=score(path,len,early?strong:0.);
  double q=x[0],k=x[3],z=x[4];
  if(q<strong)return true;
  bool preliminary=q<p[0]||(z>0&&k>=p[3]&&k>=p[4]*n&&q*std::exp(-p[1]*std::min(z,p[2])*(1-q))<p[0]);
  if(!preliminary)return false;
  return tree_score(x)>=p[8];
 }
 py::array_t<double> features(const std::vector<Path>& paths)const{py::array_t<double>out({paths.size(),size_t(15)});auto a=out.mutable_unchecked<2>();{py::gil_scoped_release release;for(size_t i=0;i<paths.size();i++){auto x=score(paths[i].data(),paths[i].size());for(size_t j=0;j<15;j++)a(i,j)=x[j];}}return out;}
 py::array_t<bool> predict(const std::vector<Path>&paths,const std::vector<double>&v,bool early=true)const{Config c(v);py::array_t<bool>out(paths.size());auto a=out.mutable_unchecked<1>();{py::gil_scoped_release release;for(size_t i=0;i<paths.size();i++)a(i)=detect(paths[i].data(),paths[i].size(),c,early);}return out;}
 py::array_t<bool> predict_direct(py::sequence paths,const std::vector<double>&v,bool early=true)const{
  Config c(v);size_t count=py::len(paths);py::array_t<bool>out(count);bool*dest=out.mutable_data();std::array<uint32_t,256>small;Path large;
  bool outer_tuple=PyTuple_Check(paths.ptr()),outer_list=PyList_Check(paths.ptr());
  for(size_t j=0;j<count;j++){
   py::object owned;PyObject*row;
   if(outer_tuple)row=PyTuple_GET_ITEM(paths.ptr(),j);else if(outer_list)row=PyList_GET_ITEM(paths.ptr(),j);else{owned=paths[j];row=owned.ptr();}
   Py_ssize_t len=PySequence_Size(row);if(len<0)throw py::error_already_set();
   uint32_t*buffer=small.data();if(len>256){large.resize(len);buffer=large.data();}
   bool tuple=PyTuple_Check(row),list=PyList_Check(row);
   for(Py_ssize_t i=0;i<len;i++){
    py::object item;PyObject*value;if(tuple)value=PyTuple_GET_ITEM(row,i);else if(list)value=PyList_GET_ITEM(row,i);else{item=py::reinterpret_steal<py::object>(PySequence_GetItem(row,i));if(!item)throw py::error_already_set();value=item.ptr();}
    unsigned long a=PyLong_AsUnsignedLong(value);if(PyErr_Occurred())throw py::error_already_set();if(a>UINT32_MAX)throw std::runtime_error("ASN outside uint32 range");buffer[i]=uint32_t(a);
   }
   dest[j]=detect(buffer,len,c,early);
  }
  return out;
 }
 py::array_t<bool> predict_csr(py::array_t<uint32_t,py::array::c_style|py::array::forcecast>asns,py::array_t<int64_t,py::array::c_style|py::array::forcecast>offsets,const std::vector<double>&v,bool early=true)const{
  auto p=asns.unchecked<1>();auto o=offsets.unchecked<1>();if(o.shape(0)<1||o(0)!=0||o(o.shape(0)-1)!=p.shape(0))throw std::runtime_error("Invalid path offsets");Config c(v);py::array_t<bool>out(o.shape(0)-1);auto a=out.mutable_unchecked<1>();const uint32_t*data=asns.data();{py::gil_scoped_release release;for(ssize_t i=0;i<a.shape(0);i++){if(o(i+1)<o(i))throw std::runtime_error("Offsets not monotonic");a(i)=detect(data+o(i),o(i+1)-o(i),c,early);}}return out;
 }
};
PYBIND11_MODULE(pathtree_engine,m){py::class_<FlatEngine>(m,"FlatEngine",py::module_local()).def(py::init<const std::string&>()).def("set_tree",&FlatEngine::set_tree).def("features",&FlatEngine::features).def("predict",&FlatEngine::predict_direct,py::arg("paths"),py::arg("config"),py::arg("early")=true).def("predict_vectors",&FlatEngine::predict,py::arg("paths"),py::arg("config"),py::arg("early")=true).def("predict_csr",&FlatEngine::predict_csr,py::arg("asns"),py::arg("offsets"),py::arg("config"),py::arg("early")=true).def_property_readonly("directed_edges",[](const FlatEngine&e){return e.edges;}).def_property_readonly("table_bytes",[](const FlatEngine&e){return e.table.size()*sizeof(Entry);});}
