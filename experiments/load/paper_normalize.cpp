#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <unordered_set>
#include <vector>
#include <algorithm>
#include <cstdint>
namespace py=pybind11;
struct Normalizer{
 std::unordered_set<uint32_t>servers;
 explicit Normalizer(const std::vector<uint32_t>&v):servers(v.begin(),v.end()){}
 py::list normalize(py::sequence paths)const{py::list out;for(py::handle obj:paths){py::sequence row=py::reinterpret_borrow<py::sequence>(obj);std::vector<uint32_t>v;bool reject=false,changed=false;for(py::handle a:row){uint32_t x=py::cast<uint32_t>(a);if(servers.count(x)){changed=true;continue;}if(x==0||x==23456||(x>=64496&&x<=131071)||x>=4200000000U){reject=true;break;}if(!v.empty()&&v.back()==x){changed=true;continue;}if(std::find(v.begin(),v.end(),x)!=v.end()){reject=true;break;}v.push_back(x);}if(reject||v.size()<2)continue;if(!changed)out.append(obj);else{py::tuple p(v.size());for(size_t i=0;i<v.size();i++)p[i]=py::int_(v[i]);out.append(p);}}return out;}
};
PYBIND11_MODULE(paper_normalize,m){py::class_<Normalizer>(m,"Normalizer").def(py::init<const std::vector<uint32_t>&>()).def("normalize",&Normalizer::normalize);}
