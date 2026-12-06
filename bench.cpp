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

int CONSULTAS=50;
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
	if(d<=0||d>100000){cout<<"dimension rara: "<<d<<endl;return false;}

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

// los puntos de consulta son puntos del propio conjunto, como pidio el profesor
vector<int> elegirConsultas()
{
	vector<int> q;
	srand(25);
	while((int)q.size()<CONSULTAS){
		int c=rand()%n;
		bool repetido=false;
		for(int i=0;i<(int)q.size();i++) if(q[i]==c) repetido=true;
		if(!repetido) q.push_back(c);
	}
	return q;
}

// vecinos reales por fuerza bruta, para poder calcular el recall
vector<vector<int> > verdadTerreno(vector<int> &consultas)
{
	vector<vector<int> > vt;
	for(int c=0;c<(int)consultas.size();c++){
		vector<pair<float,int> > d(n);
		for(int i=0;i<n;i++){
			d[i].first=dist2(consultas[c],i);
			d[i].second=i;
		}
		partial_sort(d.begin(),d.begin()+K,d.end());
		vector<int> fila;
		for(int i=0;i<K;i++) fila.push_back(d[i].second);
		vt.push_back(fila);
		cout<<"\rverdad terreno "<<c+1<<"/"<<consultas.size()<<flush;
	}
	cout<<endl;
	return vt;
}

// el medoide se aproxima sobre una muestra, calcularlo exacto sobre 1M no es viable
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

void correr(string etiqueta,bool plano,float alpha,bool medoidePrimero,bool dosPasadas,
            vector<int> &consultas,vector<vector<int> > &vt,ofstream &salida)
{
	vamana_plano=plano;
	// en dos pasadas la primera va con alpha 1 y la segunda con el alpha pedido
	vamana_alpha=dosPasadas?1.0f:alpha;

	metric_punned_t metric(dim,metric_kind_t::l2sq_k,scalar_kind_t::f32_k);
	index_dense_config_t cfg(16);
	index_dense_t indice=index_dense_t::make(metric,cfg);

	int hilos=omp_get_max_threads();
	indice.reserve(index_limits_t(n,hilos));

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
		if(i%100000==0) cout<<"  insertados "<<i<<endl;
	}

	if(dosPasadas) indice.segunda_pasada(alpha);

	chrono::high_resolution_clock::time_point t1=chrono::high_resolution_clock::now();
	double tIndizado=chrono::duration<double>(t1-t0).count();

	vector<default_key_t> claves(K);
	vector<float> distancias(K);

	double sumaRecall=0;
	double sumaTiempo=0;

	for(int c=0;c<(int)consultas.size();c++){
		int q=consultas[c];

		chrono::high_resolution_clock::time_point a=chrono::high_resolution_clock::now();
		index_dense_t::search_result_t r=indice.search(&base[(size_t)q*dim],K);
		size_t cuantos=r.dump_to(claves.data(),distancias.data());
		chrono::high_resolution_clock::time_point b=chrono::high_resolution_clock::now();

		sumaTiempo+=chrono::duration<double,milli>(b-a).count();

		int aciertos=0;
		for(size_t i=0;i<cuantos;i++)
			for(int j=0;j<K;j++)
				if((int)claves[i]==vt[c][j]) aciertos++;

		sumaRecall+=(double)aciertos/K;
	}

	double recall=sumaRecall/consultas.size();
	double tConsulta=sumaTiempo/consultas.size();

	cout<<etiqueta<<" | indizado "<<tIndizado<<" s | consulta "<<tConsulta
	    <<" ms | recall "<<recall<<endl;

	salida<<etiqueta<<","<<n<<","<<dim<<","<<tIndizado<<","<<tConsulta<<","<<recall<<"\n";
	salida.flush();
}

int main(int argc,char **argv)
{
	if(argc<3){
		cout<<"uso: ./bench archivo.fvecs nombre_dataset"<<endl;
		return 1;
	}

	if(!leerFvecs(argv[1])) return 1;
	cout<<"dataset "<<argv[2]<<": "<<n<<" vectores de "<<dim<<" dimensiones"<<endl;

	vector<int> consultas=elegirConsultas();
	vector<vector<int> > vt=verdadTerreno(consultas);

	string nombreSalida=string("resultados_")+argv[2]+".csv";
	ofstream salida(nombreSalida.c_str());
	salida<<"metodo,n,dim,tiempo_indizado_s,tiempo_consulta_ms,recall\n";

	bool barrido=(argc>=4&&string(argv[3])=="barrido");

	if(barrido){
		// barrido de alpha para elegir el valor, se corre en el dataset chico
		float valores[]={1.0f,1.1f,1.2f,1.3f,1.5f};
		for(int i=0;i<5;i++){
			char nombre[64];
			sprintf(nombre,"alpha_%.1f",valores[i]);
			correr(nombre,true,valores[i],true,true,consultas,vt,salida);
		}
	}
	else{
		correr("hnsw",false,1.0f,false,false,consultas,vt,salida);
		correr("plano",true,1.0f,false,false,consultas,vt,salida);
		correr("vamana_1pasada",true,1.2f,true,false,consultas,vt,salida);
		correr("vamana_2pasadas",true,1.2f,true,true,consultas,vt,salida);
	}

	salida.close();
	cout<<"resultados en "<<nombreSalida<<endl;
	return 0;
}
