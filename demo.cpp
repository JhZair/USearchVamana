#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <chrono>
#include <omp.h>

#include <usearch/index_dense.hpp>

using namespace unum::usearch;
using namespace std;

int n=0;
int dim=0;
vector<float> base;

int K=50;

bool leerFvecs(string ruta)
{
	ifstream f(ruta.c_str(),ios::binary);
	if(!f.is_open()){cout<<"no se pudo abrir "<<ruta<<endl;return false;}

	f.seekg(0,ios::end);
	long long bytes=f.tellg();
	f.seekg(0,ios::beg);

	int d=0;
	f.read((char*)&d,4);
	dim=d;
	long long porVector=4+4LL*d;
	n=(int)(bytes/porVector);

	base.resize((size_t)n*dim);
	f.seekg(0,ios::beg);
	for(int i=0;i<n;i++){
		int tmp=0;
		f.read((char*)&tmp,4);
		f.read((char*)&base[(size_t)i*dim],4*dim);
	}
	f.close();
	return true;
}

float dist2(int a,int b)
{
	float s=0;
	float *pa=&base[(size_t)a*dim];
	float *pb=&base[(size_t)b*dim];
	for(int j=0;j<dim;j++){
		float t=pa[j]-pb[j];
		s+=t*t;
	}
	return s;
}

int buscarMedoide()
{
	int muestra=2000;
	if(muestra>n) muestra=n;
	srand(7);
	vector<int> idx;
	for(int i=0;i<muestra;i++) idx.push_back(rand()%n);

	int mejor=idx[0];
	float mejorSuma=-1;
	for(int i=0;i<muestra;i++){
		float s=0;
		for(int j=0;j<muestra;j++) s+=sqrt(dist2(idx[i],idx[j]));
		if(mejorSuma<0||s<mejorSuma){mejorSuma=s;mejor=idx[i];}
	}
	return mejor;
}

void construir(string etiqueta,bool plano,float alpha,bool medoidePrimero,bool dosPasadas)
{
	vamana_plano=plano;
	vamana_alpha=dosPasadas?1.0f:alpha;

	metric_punned_t metric(dim,metric_kind_t::l2sq_k,scalar_kind_t::f32_k);
	index_dense_config_t cfg(16);
	index_dense_t indice=index_dense_t::make(metric,cfg);
	indice.reserve(index_limits_t(n,omp_get_max_threads()));

	chrono::high_resolution_clock::time_point t0=chrono::high_resolution_clock::now();

	int medoide=-1;
	if(medoidePrimero){
		medoide=buscarMedoide();
		indice.add(medoide,&base[(size_t)medoide*dim]);
	}

	#pragma omp parallel for schedule(dynamic,256)
	for(int i=0;i<n;i++){
		if(i==medoide) continue;
		indice.add(i,&base[(size_t)i*dim]);
	}

	if(dosPasadas) indice.segunda_pasada(alpha);

	chrono::high_resolution_clock::time_point t1=chrono::high_resolution_clock::now();

	string archivo="idx_"+etiqueta+".usearch";
	indice.save(archivo.c_str());

	cout<<etiqueta<<" construido en "<<chrono::duration<double>(t1-t0).count()
	    <<" s y guardado en "<<archivo<<endl;
}

void consultar(int q)
{
	cout<<endl;
	cout<<"CONSULTA: punto numero "<<q<<" del conjunto"<<endl;
	cout<<"buscando sus "<<K<<" vecinos mas cercanos"<<endl;
	cout<<endl;

	// vecinos reales por fuerza bruta, para poder medir el recall de esta consulta
	chrono::high_resolution_clock::time_point b0=chrono::high_resolution_clock::now();
	vector<pair<float,int> > d(n);
	for(int i=0;i<n;i++){
		d[i].first=dist2(q,i);
		d[i].second=i;
	}
	partial_sort(d.begin(),d.begin()+K,d.end());
	chrono::high_resolution_clock::time_point b1=chrono::high_resolution_clock::now();

	vector<int> verdad;
	for(int i=0;i<K;i++) verdad.push_back(d[i].second);

	cout<<"fuerza bruta: "<<chrono::duration<double,milli>(b1-b0).count()<<" ms"<<endl;
	cout<<endl;

	string nombres[3]={"hnsw","vamana","vamana2"};

	for(int m=0;m<3;m++){
		string archivo="idx_"+nombres[m]+".usearch";
		ifstream prueba(archivo.c_str());
		if(!prueba.good()) continue;
		prueba.close();

		index_dense_t indice=index_dense_t::make(archivo.c_str());

		vector<default_key_t> claves(K);
		vector<float> distancias(K);

		chrono::high_resolution_clock::time_point t0=chrono::high_resolution_clock::now();
		index_dense_t::search_result_t r=indice.search(&base[(size_t)q*dim],K);
		size_t cuantos=r.dump_to(claves.data(),distancias.data());
		chrono::high_resolution_clock::time_point t1=chrono::high_resolution_clock::now();

		int aciertos=0;
		for(size_t i=0;i<cuantos;i++)
			for(int j=0;j<K;j++)
				if((int)claves[i]==verdad[j]) aciertos++;

		cout<<nombres[m]<<": "<<chrono::duration<double,milli>(t1-t0).count()
		    <<" ms, acerto "<<aciertos<<" de "<<K
		    <<", recall "<<(double)aciertos/K<<endl;

		if(m==1||(m==2&&cuantos)){
			cout<<"   primeros 10 vecinos: ";
			for(size_t i=0;i<cuantos&&i<10;i++) cout<<claves[i]<<" ";
			cout<<endl;
			cout<<"   distancias:          ";
			for(size_t i=0;i<cuantos&&i<10;i++) cout<<(int)distancias[i]<<" ";
			cout<<endl;
		}
	}

	cout<<endl;
	cout<<"vecinos reales:       ";
	for(int i=0;i<10;i++) cout<<verdad[i]<<" ";
	cout<<endl;
}

int main(int argc,char **argv)
{
	if(argc<3){
		cout<<"uso:"<<endl;
		cout<<"  ./demo construir archivo.fvecs        construye los indices y los guarda"<<endl;
		cout<<"  ./demo consulta archivo.fvecs [punto] carga los indices y hace una consulta"<<endl;
		return 1;
	}

	string modo=argv[1];
	if(!leerFvecs(argv[2])) return 1;
	cout<<n<<" vectores de "<<dim<<" dimensiones"<<endl;

	if(modo=="construir"){
		construir("hnsw",false,1.0f,false,false);
		construir("vamana",true,1.2f,true,false);
		construir("vamana2",true,1.2f,true,true);
		return 0;
	}

	int q=-1;
	if(argc>=4) q=atoi(argv[3]);
	if(q<0||q>=n){
		srand((unsigned)time(NULL));
		q=rand()%n;
	}
	consultar(q);
	return 0;
}
