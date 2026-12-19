/*=============================================================================
*   
*   Filename : zfft_ext.cc
*   Creator : Han Zhou
*   Date : 10/16/23
*   Description : 
*
=============================================================================*/
   
#include <cmath>
#include <cassert>
#include <iostream>
 
#include "zfft.h"
#include "Tridiag.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef USE_FFTW3
#include <fftw3.h>
#endif

#ifdef USE_EIGEN3
#include <eigen3/Eigen/Dense>
#endif


//+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
namespace zfft	{	// functions start with namespace zfft
//+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

//:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
void fft(const Complex *u, Complex *f, int n)
{
  if (1 == n) {
    f[0] = u[0]; 
    return;
  } else if (2 == n) {
    f[0] = 0.5 * (u[0] + u[1]); 
    f[1] = 0.5 * (u[0] - u[1]);
    return; 
  }

  int m = n >> 1; 

  Complex *u_even = new Complex[m]; 
  Complex *u_odd 	= new Complex[m];
  Complex *f_even = new Complex[m]; 
  Complex *f_odd 	= new Complex[m];

  for (int i = 0, k = 0; i < m; i++, k += 2) {
    u_even[i] = u[k]; 
  }
  for (int i = 0, k = 1; i < m; i++, k += 2) {
    u_odd[i] = u[k]; 
  }

  fft(u_even, f_even, m); 
  fft(u_odd, f_odd, m); 

  double h = (M_PI + M_PI) / n;
  Complex omega(cos(h), -sin(h));

	Complex z, tmp;
  for (int i = 0, k = m; i < m; i++, k++) {
		Complex z = Complex(cos(i*h), -sin(i*h));
		tmp = z * f_odd[i];
    f[i] = 0.5 * (f_even[i] + tmp);
    f[k] = 0.5 * (f_even[i] - tmp); 
  }

  delete[] f_even;
  delete[] f_odd; 
  delete[] u_even;
  delete[] u_odd; 
}

//:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
void ifft(const Complex *u, Complex *f, int n)
{
  if (1 == n) {
    f[0] = u[0];
    return; 
  } else if (2 == n) {
    f[0] = u[0] + u[1]; 
    f[1] = u[0] - u[1];
    return; 
  }

  int m = n >> 1; 

  Complex *u_even = new Complex[m]; 
  Complex *u_odd 	= new Complex[m];
  Complex *f_even = new Complex[m];
  Complex *f_odd 	= new Complex[m];

  for (int i = 0, k = 0; i < m; i++, k += 2) {
    u_even[i] = u[k]; 
  }
  for (int i = 0, k = 1; i < m; i++, k += 2) {
    u_odd[i] = u[k]; 
  }

  ifft(u_even, f_even, m); 
  ifft(u_odd, f_odd, m); 

  double h = (M_PI + M_PI) / n;
  Complex omega(cos(h), sin(h)); 

	Complex z, tmp;
  for (int i = 0, k = m; i < m; i++, k++) {
		Complex z = Complex(cos(i*h), sin(i*h));
		tmp = z * f_odd[i];
    f[i] = f_even[i] + tmp;
    f[k] = f_even[i] - tmp; 
  }

  delete[] f_even; 
  delete[] f_odd; 
  delete[] u_even; 
  delete[] u_odd;
}


#ifdef USE_FFTW3

//:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
// node-centered
//:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
void FastDiffusionSolver2d_fftw3(MatrixXd &unknown, double eta, int bc, int order)
{

	int n1 = unknown.rows()-1;
	int n2 = unknown.cols()-1;

	int N;

	if (bc == ZFFT_DIRICHLET) {
		N = (n1-1)*(n2-1);
	} else if (bc == ZFFT_NEUMANN) {
		N = (n1+1)*(n2+1);
	} else if (bc == ZFFT_PERIODIC) {
		N = n1*n2;
	}

	double 			 *f_r = 0;
	fftw_complex *f_c = 0;

	if (bc == ZFFT_DIRICHLET || bc == ZFFT_NEUMANN) {
		f_r = new double[N];
	} else if (bc == ZFFT_PERIODIC) {
		f_c = new fftw_complex[N];
	}


	if (bc == ZFFT_DIRICHLET) {

#pragma omp parallel for collapse(2)
		for(int i = 1; i < n1; i++){
			for(int j = 1; j < n2; j++){
				int l = (i-1)*(n2-1) + j-1;
				f_r[l] = unknown[i][j];
			}
		}

	} else if (bc == ZFFT_NEUMANN) {

#pragma omp parallel for collapse(2)
		for(int i = 0; i <= n1; i++){
			for(int j = 0; j <= n2; j++){
				int l = i*(n2+1) + j;
				f_r[l] = unknown[i][j];
			}
		}

	} else if (bc == ZFFT_PERIODIC) {

#pragma omp parallel for collapse(2)
		for(int i = 0; i < n1; i++){
			for(int j = 0; j < n2; j++){
				int l = i * n2 + j;
				f_c[l][0] = unknown[i][j];
				f_c[l][1] = 0.0;
			}
		}

	}

	int status = fftw_init_threads();
	if (status == 0) {
		std::cout << "failed to init threads." << std::endl;
		exit(1);
	}
	fftw_plan_with_nthreads(omp_get_max_threads());

	fftw_plan p;

	if (bc == ZFFT_DIRICHLET) {
		p = fftw_plan_r2r_2d(n1-1, n2-1, f_r, f_r, FFTW_RODFT00, 
												 FFTW_RODFT00, FFTW_ESTIMATE);

	} else if (bc == ZFFT_NEUMANN) {
		p = fftw_plan_r2r_2d(n1+1, n2+1, f_r, f_r, FFTW_REDFT00, 
												 FFTW_REDFT00, FFTW_ESTIMATE);

	} else if (bc == ZFFT_PERIODIC) {
		p = fftw_plan_dft_2d(n1, n2, f_c, f_c, FFTW_FORWARD, FFTW_ESTIMATE);
	} 

	fftw_execute(p);
	fftw_destroy_plan(p);

	double C0, C1, C2;

	if (order == ZFFT_TWO) {
		C0 = 4.0 + eta;
		C1 = 2.0;
		C2 = 0.0;
	} else if (order == ZFFT_FOUR) {
		C0 = 10.0 / 3.0 + 2.0 / 3.0 * eta;
		C1 = 2.0 * (2.0 / 3.0 - eta / 12.0);
		C2 = 4.0 * 1.0 / 6.0;
	}

	double h1, h2;

	if (bc == ZFFT_DIRICHLET || bc == ZFFT_NEUMANN) {
		h1 = M_PI/n1;
		h2 = M_PI/n2;
	} else if (bc == ZFFT_PERIODIC) {
		h1 = 2.0*M_PI/n1;
		h2 = 2.0*M_PI/n2;
	}

	double *csi = new double[n1+1];
	double *csj = new double[n2+1];

	for(int i = 0; i <= n1; i++){
		csi[i] = cos(i * h1);
	}
	for(int j = 0; j <= n2; j++){
		csj[j] = cos(j * h2);
	}
	

	if (bc == ZFFT_DIRICHLET) {

#pragma omp parallel for collapse(2)
		for(int i = 1; i < n1; i++){
			for(int j = 1; j < n2; j++){
				int l = (i-1)*(n2-1) + j-1;

				double cs1 = csi[i];
				double cs2 = csj[j];

				double s1 = cs1 + cs2;
				double s2 = cs1 * cs2;

				double lambda = C0 - (C1 * s1 + C2 * s2);
				f_r[l] /= lambda;
				
			}
		}

	} else if (bc == ZFFT_NEUMANN) {

#pragma omp parallel for collapse(2)
		for(int i = 0; i <= n1; i++){
			for(int j = 0; j <= n2; j++){

				int l = i*(n2+1) + j;

				double cs1 = csi[i];
				double cs2 = csj[j];

				double s1 = cs1 + cs2;
				double s2 = cs1 * cs2;

				double lambda = C0 - (C1 * s1 + C2 * s2);
				f_r[l] /= lambda;
				
			}
		}

		if (fabs(eta) < 1.0e-12) {
			f_r[0] = 0.0;
		} 

	} else if (bc == ZFFT_PERIODIC) {

#pragma omp parallel for collapse(2)
		for(int i = 0; i < n1; i++){
			for(int j = 0; j < n2; j++){

				int l = i * n2 + j;

				double cs1 = csi[i];
				double cs2 = csj[j];

				double s1 = cs1 + cs2;
				double s2 = cs1 * cs2;

				double lambda = C0 - (C1 * s1 + C2 * s2);

				f_c[l][0] /= lambda;
				f_c[l][1] /= lambda;
				
			}
		}

		if (fabs(eta) < 1.0e-12) {
			f_c[0][0] = f_c[0][1] = 0.0;
		}

	} 

	delete[] csi;
	delete[] csj;

	if (bc == ZFFT_DIRICHLET) {
		p = fftw_plan_r2r_2d(n1-1, n2-1, f_r, f_r, FFTW_RODFT00, 
											 	 FFTW_RODFT00, FFTW_ESTIMATE);
	} else if (bc == ZFFT_NEUMANN) {
		p = fftw_plan_r2r_2d(n1+1, n2+1, f_r, f_r, FFTW_REDFT00, 
											 	 FFTW_REDFT00, FFTW_ESTIMATE);
	} else if (bc == ZFFT_PERIODIC) {
		p = fftw_plan_dft_2d(n1, n2, f_c, f_c, FFTW_BACKWARD, FFTW_ESTIMATE);
	} 

	fftw_execute(p);
	fftw_destroy_plan(p);

	if (bc == ZFFT_DIRICHLET) {

		double r_deno = 0.25 / (n1*n2);

#pragma omp parallel for collapse(2)
		for(int i = 1; i < n1; i++){
			for(int j = 1; j < n2; j++){
				int l = (i-1)*(n2-1) + j-1;
				unknown[i][j] = f_r[l] * r_deno;
			}
		}

	} else if (bc == ZFFT_NEUMANN) {

		double r_deno = 0.25 / (n1*n2);

#pragma omp parallel for collapse(2)
		for(int i = 0; i <= n1; i++){
			for(int j = 0; j <= n2; j++){
				int l = i*(n2+1) + j;
				unknown[i][j] = f_r[l] * r_deno;
				
			}
		}


	} else if (bc == ZFFT_PERIODIC) {

#pragma omp parallel for collapse(2)
		for(int i = 0; i < n1; i++){
			for(int j = 0; j < n2; j++){
				int l = i * n2 + j;
				unknown[i][j] = f_c[l][0] / N;
				
			}
		}

		for(int i = 0; i <= n1; i++){
			unknown[i][n2] = unknown[i][0];
			unknown[n1][i] = unknown[0][i];
		}

	} 


	if (f_r != 0) {
		delete[] f_r;
		f_r = 0;
	}
	if (f_c != 0) {
		delete[] f_c;
		f_c = 0;
	}

	fftw_cleanup_threads();
}

//:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
void FastDiffusionSolver3d_fftw3(TensorXd &unknown, double eta, int bc, int order)
{
	int dim[3];
	unknown.get_dim(dim);

	int n1 = dim[0]-1;
	int n2 = dim[1]-1;
	int n3 = dim[2]-1;

	int N;

	if (bc == ZFFT_DIRICHLET) {
		N = (n1-1)*(n2-1)*(n3-1);
	} else if (bc == ZFFT_NEUMANN) {
		N = (n1+1)*(n2+1)*(n3+1);
	} else if (bc == ZFFT_PERIODIC) {
		N = n1*n2*n3;
	}

	double 			 *f_r = 0;
	fftw_complex *f_c = 0;

	if (bc == ZFFT_DIRICHLET || bc == ZFFT_NEUMANN) {
		f_r = new double[N];
	} else if (bc == ZFFT_PERIODIC) {
		f_c = new fftw_complex[N];
	}


	if (bc == ZFFT_DIRICHLET) {

#pragma omp parallel for collapse(3)
		for(int i = 1; i < n1; i++){
			for(int j = 1; j < n2; j++){
				for(int k = 1; k < n3; k++){
					int l = ((i-1)*(n2-1) + j-1)*(n3-1) + k-1;
					f_r[l] = unknown[i][j][k];
				}
			}
		}

	} else if (bc == ZFFT_NEUMANN) {

#pragma omp parallel for collapse(3)
		for(int i = 0; i <= n1; i++){
			for(int j = 0; j <= n2; j++){
				for(int k = 0; k <= n3; k++){
					int l = (i*(n2+1) + j)*(n3+1) + k;
					f_r[l] = unknown[i][j][k];
				}
			}
		}

	} else if (bc == ZFFT_PERIODIC) {

#pragma omp parallel for collapse(3)
		for(int i = 0; i < n1; i++){
			for(int j = 0; j < n2; j++){
				for(int k = 0; k < n3; k++){
					int l = (i * n2 + j) * n3 + k;
					f_c[l][0] = unknown[i][j][k];
					f_c[l][1] = 0.0;
				}
			}
		}

	}

	int status = fftw_init_threads();
	if (status == 0) {
		std::cout << "failed to init threads." << std::endl;
		exit(1);
	}
	fftw_plan_with_nthreads(omp_get_max_threads());

	fftw_plan p;

	if (bc == ZFFT_DIRICHLET) {
		p = fftw_plan_r2r_3d(n1-1, n2-1, n3-1, f_r, f_r, FFTW_RODFT00, 
												 FFTW_RODFT00, FFTW_RODFT00, FFTW_ESTIMATE);

	} else if (bc == ZFFT_NEUMANN) {
		p = fftw_plan_r2r_3d(n1+1, n2+1, n3+1, f_r, f_r, FFTW_REDFT00, 
												 FFTW_REDFT00, FFTW_REDFT00, FFTW_ESTIMATE);

	} else if (bc == ZFFT_PERIODIC) {
		p = fftw_plan_dft_3d(n1, n2, n3, f_c, f_c, FFTW_FORWARD, FFTW_ESTIMATE);
	} 

	fftw_execute(p);
	fftw_destroy_plan(p);

	double C0, C1, C2, C3;

	if (order == ZFFT_TWO) {
		C0 = 6.0 + eta;
		C1 = 2.0;
		C2 = 0.0;
		C3 = 0.0;
	} else if (order == ZFFT_FOUR) {
		C0 = 25.0 / 6.0 + 0.5 * eta;
		C1 = (5.0 - eta) / 6.0;
		C2 = 0.5;
		C3 = 1.0 / 6.0;
	}

	double h1, h2, h3;

	if (bc == ZFFT_DIRICHLET || bc == ZFFT_NEUMANN) {
		h1 = M_PI/n1;
		h2 = M_PI/n2;
		h3 = M_PI/n3;
	} else if (bc == ZFFT_PERIODIC) {
		h1 = 2.0*M_PI/n1;
		h2 = 2.0*M_PI/n2;
		h3 = 2.0*M_PI/n3;
	}

	double *csi = new double[n1+1];
	double *csj = new double[n2+1];
	double *csk = new double[n3+1];

	for(int i = 0; i <= n1; i++){
		csi[i] = cos(i*h1);
	}
	for(int j = 0; j <= n2; j++){
		csj[j] = cos(j*h2);
	}
	for(int k = 0; k <= n3; k++){
		csk[k] = cos(k*h3);
	}
	

	if (bc == ZFFT_DIRICHLET) {

#pragma omp parallel for collapse(3)
		for(int i = 1; i < n1; i++){
			for(int j = 1; j < n2; j++){
				for(int k = 1; k < n3; k++){
					int l = ((i-1)*(n2-1) + j-1)*(n3-1) + k-1;

					double cs1 = csi[i];
					double cs2 = csj[j];
					double cs3 = csk[k];

					double s1 = cs1 + cs2 + cs3;
					double s2 = cs1 * cs2 + cs2 * cs3 + cs3 * cs1;
					double s3 = cs1 * cs2 * cs3;

					double lambda = C0 - (C1 * s1 + C2 * s2 + C3 * s3);
					f_r[l] /= lambda;
				}
			}
		}

	} else if (bc == ZFFT_NEUMANN) {

#pragma omp parallel for collapse(3)
		for(int i = 0; i <= n1; i++){
			for(int j = 0; j <= n2; j++){
				for(int k = 0; k <= n3; k++){
					int l = (i*(n2+1) + j)*(n3+1) + k;

					double cs1 = csi[i];
					double cs2 = csj[j];
					double cs3 = csk[k];

					double s1 = cs1 + cs2 + cs3;
					double s2 = cs1 * cs2 + cs2 * cs3 + cs3 * cs1;
					double s3 = cs1 * cs2 * cs3;

					double lambda = C0 - (C1 * s1 + C2 * s2 + C3 * s3);
					f_r[l] /= lambda;
				}
			}
		}

		if (fabs(eta) < 1.0e-12) {
			f_r[0] = 0.0;
		} 

	} else if (bc == ZFFT_PERIODIC) {

#pragma omp parallel for collapse(3)
		for(int i = 0; i < n1; i++){
			for(int j = 0; j < n2; j++){
				for(int k = 0; k < n3; k++){

					int l = (i * n2 + j) * n3 + k;

					double cs1 = csi[i];
					double cs2 = csj[j];
					double cs3 = csk[k];

					double s1 = cs1 + cs2 + cs3;
					double s2 = cs1 * cs2 + cs2 * cs3 + cs3 * cs1;
					double s3 = cs1 * cs2 * cs3;

					double lambda = C0 - (C1 * s1 + C2 * s2 + C3 * s3);

					f_c[l][0] /= lambda;
					f_c[l][1] /= lambda;
				}
			}
		}

		if (fabs(eta) < 1.0e-12) {
			f_c[0][0] = f_c[0][1] = 0.0;
		}

	} 

	delete[] csi;
	delete[] csj;
	delete[] csk;

	if (bc == ZFFT_DIRICHLET) {
		p = fftw_plan_r2r_3d(n1-1, n2-1, n3-1, f_r, f_r, FFTW_RODFT00, 
											 	 FFTW_RODFT00, FFTW_RODFT00, FFTW_ESTIMATE);
	} else if (bc == ZFFT_NEUMANN) {
		p = fftw_plan_r2r_3d(n1+1, n2+1, n3+1, f_r, f_r, FFTW_REDFT00, 
											 	 FFTW_REDFT00, FFTW_REDFT00, FFTW_ESTIMATE);
	} else if (bc == ZFFT_PERIODIC) {
		p = fftw_plan_dft_3d(n1, n2, n3, f_c, f_c, FFTW_BACKWARD, FFTW_ESTIMATE);
	} 

	fftw_execute(p);
	fftw_destroy_plan(p);

	if (bc == ZFFT_DIRICHLET) {

		double r_deno = 0.125 / (n1*n2*n3);

#pragma omp parallel for collapse(3)
		for(int i = 1; i < n1; i++){
			for(int j = 1; j < n2; j++){
				for(int k = 1; k < n3; k++){
					int l = ((i-1)*(n2-1) + j-1)*(n3-1) + k-1;
					unknown[i][j][k] = f_r[l] * r_deno;
				}
			}
		}

	} else if (bc == ZFFT_NEUMANN) {

		double r_deno = 0.125 / (n1*n2*n3);

#pragma omp parallel for collapse(3)
		for(int i = 0; i <= n1; i++){
			for(int j = 0; j <= n2; j++){
				for(int k = 0; k <= n3; k++){
					int l = (i*(n2+1) + j)*(n3+1) + k;
					unknown[i][j][k] = f_r[l] * r_deno;
				}
			}
		}


	} else if (bc == ZFFT_PERIODIC) {

#pragma omp parallel for collapse(3)
		for(int i = 0; i < n1; i++){
			for(int j = 0; j < n2; j++){
				for(int k = 0; k < n3; k++){
					int l = (i * n2 + j) * n3 + k;
					unknown[i][j][k] = f_c[l][0] / N;
				}
			}
		}

		for(int i = 0; i <= n1; i++){
			for(int j = 0; j <= n2; j++){
				unknown[i][j][n3] = unknown[i][j][0];
				unknown[i][n2][j] = unknown[i][0][j];
				unknown[n1][i][j] = unknown[0][i][j];
			}
		}

	} 


	if (f_r != 0) {
		delete[] f_r;
		f_r = 0;
	}
	if (f_c != 0) {
		delete[] f_c;
		f_c = 0;
	}

	fftw_cleanup_threads();
}

#endif

//+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
//:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
}	// functions start with namespace zfft
//+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
