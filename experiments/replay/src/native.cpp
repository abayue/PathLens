#include "experiment_engine.hpp"
#include <memory>
#include <utility>

using Bytes = py::array_t<uint8_t, py::array::c_style>;
using Positions = py::array_t<int32_t, py::array::c_style>;
using ASNs = py::array_t<uint32_t, py::array::c_style>;
using Offsets = py::array_t<int64_t, py::array::c_style>;

struct PathBatch {
    const uint32_t* asns;
    const int64_t* offsets;
    size_t size;
    PathBatch(const ASNs& a, const Offsets& o) {
        if (a.ndim() != 1 || o.ndim() != 1 || o.size() < 1)
            throw std::invalid_argument("Expected CSR path batch");
        asns = a.data();
        offsets = o.data();
        size = o.size() - 1;
        if (offsets[0] != 0 || offsets[size] != a.size())
            throw std::invalid_argument("Invalid path offsets");
    }
    const uint32_t* path(size_t i) const { return asns + offsets[i]; }
    size_t length(size_t i) const { return size_t(offsets[i+1] - offsets[i]); }
};

struct Tree {
    std::vector<int> left, right, feature;
    std::vector<double> threshold, value;
    explicit Tree(const py::dict& model)
        : left(model["left"].cast<std::vector<int>>()),
          right(model["right"].cast<std::vector<int>>()),
          feature(model["feature"].cast<std::vector<int>>()),
          threshold(model["threshold"].cast<std::vector<double>>()),
          value(model["value"].cast<std::vector<double>>()) {}
    bool alert(const std::array<double, 15>& x, double gate) const {
        int node = 0;
        while (left[node] >= 0)
            node = float(x[feature[node]]) <= threshold[node] ? left[node] : right[node];
        return value[node] >= gate;
    }
};

struct StressEngine : FlatEngine {
    using FlatEngine::FlatEngine;

    std::unique_ptr<StressEngine> mixed(double alpha, bool sharper) const {
        auto out = std::make_unique<StressEngine>(*this);
        for (auto& e : out->table) {
            if (!e.key || e.down < 0) continue;
            double p[3] = {e.down, std::max(0., 1. - e.down - e.up), e.up};
            const double mass = p[0] + p[1] + p[2];
            for (double& v : p) v /= mass;
            double target[3] = {1./3., 1./3., 1./3.};
            if (sharper) {
                const double high = std::max({p[0], p[1], p[2]});
                int tied = 0;
                for (int j = 0; j < 3; ++j) tied += std::abs(p[j] - high) <= 1e-12;
                for (int j = 0; j < 3; ++j)
                    target[j] = std::abs(p[j] - high) <= 1e-12 ? 1. / tied : 0.;
            }
            e.down = (1.-alpha)*p[0] + alpha*target[0];
            e.up = (1.-alpha)*p[2] + alpha*target[2];
        }
        return out;
    }

    std::pair<std::unique_ptr<StressEngine>, double> deleted(uint64_t seed, double fraction) const {
        auto out = std::make_unique<StressEngine>(*this);
        const auto limit = uint64_t(fraction * std::ldexp(1., 64));
        const uint64_t salt = mix(seed + 0x9e3779b97f4a7c15ULL);
        size_t total = 0, removed = 0;
        for (auto& e : out->table) {
            if (!e.key || e.down < 0) continue;
            ++total;
            const auto a = uint32_t(e.key >> 32), b = uint32_t(e.key);
            if (mix(key(std::min(a,b), std::max(a,b)) ^ salt) < limit) {
                e.down = -1.;
                ++removed;
            }
        }
        return {std::move(out), total ? double(removed)/total : 0.};
    }

    // 0 = clear at screening, 1 = direct alarm, 2 = candidate for tree review.
    static uint8_t state(const std::array<double,15>& x, const Config& c) {
        const auto& p = c.p;
        const double n = x[2], q = x[0], k = x[3], z = x[4];
        const double strong = p[7]>0 && n>=p[7] ? std::max(p[5],p[6]) : p[5];
        if (q < strong) return 1;
        return q<p[0] || (z>0 && k>=p[3] && k>=p[4]*n &&
            q*std::exp(-p[1]*std::min(z,p[2])*(1-q))<p[0]) ? 2 : 0;
    }

    py::tuple evaluate(const ASNs& a, const Offsets& o, const std::vector<double>& gates,
                       const std::vector<Tree>& trees) const {
        PathBatch batch(a,o);
        Config config(gates);
        Bytes flags({batch.size, trees.size()});
        Bytes states(batch.size);
        auto* f = flags.mutable_data();
        auto* s = states.mutable_data();
        {
            py::gil_scoped_release release;
            for (size_t i = 0; i < batch.size; ++i) {
                const auto x = score(batch.path(i), batch.length(i));
                s[i] = state(x, config);
                for (size_t k = 0; k < trees.size(); ++k)
                    f[i*trees.size()+k] = s[i]==2 ? trees[k].alert(x, config.p[8]) : s[i]==1;
            }
        }
        return py::make_tuple(flags, states);
    }

    Positions choose_triplets(const ASNs& a, const Offsets& o, const Bytes& states,
                              uint64_t seed, const StressEngine* other) const {
        PathBatch batch(a,o);
        if (states.ndim()!=1 || size_t(states.size())!=batch.size)
            throw std::invalid_argument("State count mismatch");
        Positions out(batch.size);
        const auto* s = states.data();
        auto* pos = out.mutable_data();
        {
            py::gil_scoped_release release;
            std::vector<int> eligible;
            for (size_t i = 0; i < batch.size; ++i) {
                pos[i] = -1;
                if (s[i]!=2) continue;
                eligible.clear();
                const auto* path = batch.path(i);
                bool previous = false;
                for (size_t j = 1; j < batch.length(i); ++j) {
                    const uint64_t edge = key(path[j-1],path[j]);
                    const bool known = find(edge) && (!other || other->find(edge));
                    if (previous && known) eligible.push_back(int(j));
                    previous = known;
                }
                if (!eligible.empty())
                    pos[i] = eligible[mix(seed ^ mix(i+1)) % eligible.size()];
            }
        }
        return out;
    }

    Bytes shifted(const ASNs& a, const Offsets& o, const Bytes& states, const Positions& positions,
                  double delta, double threshold, const std::vector<Tree>& trees) const {
        PathBatch batch(a,o);
        if (states.ndim()!=1 || positions.ndim()!=1 ||
            size_t(states.size())!=batch.size || size_t(positions.size())!=batch.size)
            throw std::invalid_argument("Perturbation index count mismatch");
        Bytes flags({batch.size, trees.size()});
        auto* f = flags.mutable_data();
        const auto* s = states.data();
        const auto* pos = positions.data();
        {
            py::gil_scoped_release release;
            for (size_t i = 0; i < batch.size; ++i) {
                std::array<double,15> x{};
                if (s[i]==2) x = score(batch.path(i), batch.length(i), 0., pos[i], delta);
                for (size_t k = 0; k < trees.size(); ++k)
                    f[i*trees.size()+k] = s[i]==2 ? trees[k].alert(x, threshold) : s[i]==1;
            }
        }
        return flags;
    }

    // The frozen PathProb formula preserves the last known c2p probability across gaps.
    py::tuple pathprob(const ASNs& a, const Offsets& o, const Positions& positions, double delta) const {
        PathBatch batch(a,o);
        if (positions.ndim()!=1 || (positions.size() && size_t(positions.size())!=batch.size))
            throw std::invalid_argument("Perturbation index count mismatch");
        Bytes flags(batch.size);
        auto* out = flags.mutable_data();
        const auto* pos = positions.size() ? positions.data() : nullptr;
        size_t applied = 0;
        {
            py::gil_scoped_release release;
            for (size_t i = 0; i < batch.size; ++i) {
                const auto* p = batch.path(i);
                double minimum = 1., previous = 1.;
                int previous_index = -1;
                for (size_t j = 1; j < batch.length(i); ++j) {
                    const auto* e = find(key(p[j-1], p[j]));
                    if (!e) continue;
                    double value = e->down + previous - e->down*previous;
                    if (pos && pos[i]==int(j) && previous_index==int(j)-1) {
                        value = std::clamp(value+delta,0.,1.);
                        ++applied;
                    }
                    minimum = std::min(minimum,value);
                    previous = e->up;
                    previous_index = int(j);
                }
                out[i] = minimum < .35;
            }
        }
        return py::make_tuple(flags, applied);
    }
};

PYBIND11_MODULE(_pathlens_robustness, m) {
    py::class_<Tree>(m,"Tree").def(py::init<const py::dict&>());
    py::class_<StressEngine>(m,"StressEngine")
        .def(py::init<const std::string&>())
        .def("mixed", &StressEngine::mixed)
        .def("deleted", &StressEngine::deleted)
        .def("evaluate", &StressEngine::evaluate)
        .def("choose_triplets", &StressEngine::choose_triplets, py::arg("asns"), py::arg("offsets"),
             py::arg("states"), py::arg("seed"), py::arg("other") = nullptr)
        .def("shifted", &StressEngine::shifted)
        .def("pathprob", &StressEngine::pathprob);
}
