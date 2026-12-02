#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <vector>
#include <array>
#include <cstdint>
#include <stdexcept>
namespace py=pybind11;
static uint64_t key(uint32_t a,uint32_t b){return(uint64_t(a)<<32)|b;}
static uint64_t mix(uint64_t v){v^=v>>30;v*=0xbf58476d1ce4e5b9ULL;v^=v>>27;v*=0x94d049bb133111ebULL;return v^(v>>31);}
struct Entry{uint64_t k=0;int rel=-1;};
struct VF{
 std::vector<Entry>table;size_t mask;
 explicit VF(const std::vector<std::vector<uint64_t>>&rows){size_t n=8;while(n<rows.size()*2.8)n<<=1;table.resize(n);mask=n-1;for(auto&r:rows){if(r.size()!=3||r[0]>UINT32_MAX||r[1]>UINT32_MAX||r[2]>3)throw std::runtime_error("Invalid relation");int v=r[2];put(key(r[0],r[1]),v);put(key(r[1],r[0]),v==1?2:v==2?1:v);}}
 void put(uint64_t k,int v){if(!k)throw std::runtime_error("Zero key");size_t i=mix(k)&mask;while(table[i].k&&table[i].k!=k)i=(i+1)&mask;table[i]={k,v};}
 int find(uint64_t k)const{if(!k)return-1;size_t i=mix(k)&mask;while(table[i].k){if(table[i].k==k)return table[i].rel;i=(i+1)&mask;}return-1;}
 bool detect(const uint32_t*p,size_t n)const{int stage=0;for(size_t i=1;i<n;i++){int r=find(key(p[i-1],p[i]));if(r<0){stage=0;continue;}if(r==3)continue;if(r==1){if(stage>0)return true;}else if(r==0){if(stage>0)return true;stage=1;}else if(r==2)stage=2;}return false;}
 py::array_t<bool>predict(py::sequence paths)const{size_t n=py::len(paths);py::array_t<bool>out(n);bool*dest=out.mutable_data();std::array<uint32_t,256>small;std::vector<uint32_t>large;bool ot=PyTuple_Check(paths.ptr()),ol=PyList_Check(paths.ptr());for(size_t j=0;j<n;j++){py::object owned;PyObject*row;if(ot)row=PyTuple_GET_ITEM(paths.ptr(),j);else if(ol)row=PyList_GET_ITEM(paths.ptr(),j);else{owned=paths[j];row=owned.ptr();}Py_ssize_t len=PySequence_Size(row);if(len<0)throw py::error_already_set();uint32_t*p=small.data();if(len>256){large.resize(len);p=large.data();}bool t=PyTuple_Check(row),l=PyList_Check(row);for(Py_ssize_t i=0;i<len;i++){py::object obj;PyObject*v;if(t)v=PyTuple_GET_ITEM(row,i);else if(l)v=PyList_GET_ITEM(row,i);else{obj=py::reinterpret_steal<py::object>(PySequence_GetItem(row,i));if(!obj)throw py::error_already_set();v=obj.ptr();}unsigned long a=PyLong_AsUnsignedLong(v);if(PyErr_Occurred())throw py::error_already_set();if(a>UINT32_MAX)throw std::runtime_error("Invalid ASN");p[i]=uint32_t(a);}dest[j]=detect(p,len);}return out;}
};
PYBIND11_MODULE(comparison_vf,m){py::class_<VF>(m,"VF",py::module_local()).def(py::init<const std::vector<std::vector<uint64_t>>&>()).def("predict",&VF::predict);}
