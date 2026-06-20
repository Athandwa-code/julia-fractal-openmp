#include <iostream>
#include <fstream>
#include <cstdlib>
#include <omp.h>
using namespace std;

#define DIM 768

struct cuComplex {
    float r;
    float i;
    cuComplex(float a, float b) : r(a), i(b) {}
    float magnitude2(void) { return r * r + i * i; }
    cuComplex operator*(const cuComplex& a) {
        return cuComplex(r * a.r - i * a.i, i * a.r + r * a.i);
    }
    cuComplex operator+(const cuComplex& a) {
        return cuComplex(r + a.r, i + a.i);
    }
};

int julia(int x, int y) {
    const float scale = 1.5;
    float jx = scale * (float)(DIM / 2 - x) / (DIM / 2);
    float jy = scale * (float)(DIM / 2 - y) / (DIM / 2);

    cuComplex c(-0.7269, 0.1889);
    cuComplex a(jx, jy);

    for (int i = 0; i < 300; i++) {
        a = a * a + c;
        if (a.magnitude2() > 1000)
            return 0;
    }
    return 1;
}

/* Students should parallelize this */
// OpenMP for construct (automatic decomposition)
void kernel_omp(unsigned char* ptr) {
    #pragma omp parallel for collapse(2)
    for (int y = 0; y < DIM; y++) {
        for (int x = 0; x < DIM; x++) {
            int offset = x + y * DIM;
            int juliaValue = julia(x, y);
            ptr[offset * 3 + 0] = 255 * juliaValue;
            ptr[offset * 3 + 1] = 0;
            ptr[offset * 3 + 2] = 0;
        }
    }
}

void kernel_serial(unsigned char* ptr) {
    for (int y = 0; y < DIM; y++) {
        for (int x = 0; x < DIM; x++) {
            int offset = x + y * DIM;

            int juliaValue = julia(x, y);
            ptr[offset * 3 + 0] = 255 * juliaValue;
            ptr[offset * 3 + 1] = 0;
            ptr[offset * 3 + 2] = 0;
        }
    }
}

// 1D Row-wise manual decomposition
void kernel_row(unsigned char* ptr) {
    #pragma omp parallel
    {
        int id = omp_get_thread_num();
        int nthreads = omp_get_num_threads();

        for (int y = id; y < DIM; y += nthreads) {
            for (int x = 0; x < DIM; x++) {
                int offset = x + y * DIM;
                int juliaValue = julia(x, y);
                ptr[offset * 3 + 0] = 255 * juliaValue;
                ptr[offset * 3 + 1] = 0;
                ptr[offset * 3 + 2] = 0;
            }
        }
    }
}

// 1D Column-wise manual decomposition
void kernel_column(unsigned char* ptr) {
    #pragma omp parallel
    {
        int id = omp_get_thread_num();
        int nthreads = omp_get_num_threads();

        for (int x = id; x < DIM; x += nthreads) {
            for (int y = 0; y < DIM; y++) {
                int offset = x + y * DIM;
                int juliaValue = julia(x, y);
                ptr[offset * 3 + 0] = 255 * juliaValue;
                ptr[offset * 3 + 1] = 0;
                ptr[offset * 3 + 2] = 0;
            }
        }
    }
}

void kernel_row_block(unsigned char* ptr) {
    #pragma omp parallel
    {
        int id = omp_get_thread_num();
        int nthreads = omp_get_num_threads();

        int rows_per_thread = DIM / nthreads;
        int start_row = id * rows_per_thread;
        int end_row = (id == nthreads - 1) ? DIM : start_row + rows_per_thread;

        for (int y = start_row; y < end_row; y++) {
            for (int x = 0; x < DIM; x++) {
                int offset = x + y * DIM;
                int juliaValue = julia(x, y);
                ptr[offset * 3 + 0] = 255 * juliaValue;
                ptr[offset * 3 + 1] = 0;
                ptr[offset * 3 + 2] = 0;
            }
        }
    }
}

// 2D Column-block manual decomposition
void kernel_column_block(unsigned char* ptr) {
    #pragma omp parallel
    {
        int id = omp_get_thread_num();
        int nthreads = omp_get_num_threads();

        int cols_per_thread = DIM / nthreads;
        int start_col = id * cols_per_thread;
        int end_col = (id == nthreads - 1) ? DIM : start_col + cols_per_thread;

        for (int x = start_col; x < end_col; x++) {
            for (int y = 0; y < DIM; y++) {
                int offset = x + y * DIM;
                int juliaValue = julia(x, y);
                ptr[offset * 3 + 0] = 255 * juliaValue;
                ptr[offset * 3 + 1] = 0;
                ptr[offset * 3 + 2] = 0;
            }
        }
    }
}

/* Save image as PPM */
void save_ppm(const char* filename, unsigned char* data, int width, int height) {
    ofstream file(filename, ios::binary);
    file << "P6\n" << width << " " << height << "\n255\n";
    file.write(reinterpret_cast<char*>(data), width * height * 3);
    file.close();
}

int main(void) {
    unsigned char* image_serial = new unsigned char[DIM * DIM * 3];
    unsigned char* image_row = new unsigned char[DIM * DIM * 3];
    unsigned char* image_col = new unsigned char[DIM * DIM * 3];
    unsigned char* image_row_block = new unsigned char[DIM * DIM * 3];
    unsigned char* image_col_block = new unsigned char[DIM * DIM * 3];
    unsigned char* image_omp = new unsigned char[DIM * DIM * 3];

    // Serial run
    double start_serial = omp_get_wtime();
    kernel_serial(image_serial);
    double finish_serial = omp_get_wtime() - start_serial;
    cout << "Serial time: " << finish_serial << endl;

    // 1D Row-wise
    double start_row = omp_get_wtime();
    kernel_row(image_row);
    double finish_row = omp_get_wtime() - start_row;
    cout << "1D Row-wise time: " << finish_row
         << " | Speedup: " << finish_serial / finish_row << endl;

    // 1D Column-wise
    double start_col = omp_get_wtime();
    kernel_column(image_col);
    double finish_col = omp_get_wtime() - start_col;
    cout << "1D Column-wise time: " << finish_col
         << " | Speedup: " << finish_serial / finish_col << endl;

    // 2D Row-block
    double start_row_block = omp_get_wtime();
    kernel_row_block(image_row_block);
    double finish_row_block = omp_get_wtime() - start_row_block;
    cout << "2D Row-block time: " << finish_row_block
         << " | Speedup: " << finish_serial / finish_row_block << endl;

    // 2D Column-block
    double start_col_block = omp_get_wtime();
    kernel_column_block(image_col_block);
    double finish_col_block = omp_get_wtime() - start_col_block;
    cout << "2D Column-block time: " << finish_col_block
         << " | Speedup: " << finish_serial / finish_col_block << endl;

    // OpenMP for
    double start_omp = omp_get_wtime();
    kernel_omp(image_omp);
    double finish_omp = omp_get_wtime() - start_omp;
    cout << "OpenMP for time: " << finish_omp
         << " | Speedup: " << finish_serial / finish_omp << endl;

    // Save images
    save_ppm("output/fractal_serial.ppm", image_serial, DIM, DIM);
    save_ppm("output/fractal_row.ppm", image_row, DIM, DIM);
    save_ppm("output/fractal_column.ppm", image_col, DIM, DIM);
    save_ppm("output/fractal_row_block.ppm", image_row_block, DIM, DIM);
    save_ppm("output/fractal_col_block.ppm", image_col_block, DIM, DIM);
    save_ppm("output/fractal_omp.ppm", image_omp, DIM, DIM);

    delete[] image_serial;
    delete[] image_row;
    delete[] image_col;
    delete[] image_row_block;
    delete[] image_col_block;
    delete[] image_omp;

    return 0;
}