<div align="center">

# 🚀 GPU-Accelerated Image Processing Using CUDA

### High-Performance RGB-to-Grayscale Image Processing with NVIDIA CUDA C++

<p>
  <img src="https://img.shields.io/badge/CUDA-C%2B%2B-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/Platform-GPU-blue?style=for-the-badge" alt="GPU">
  <img src="https://img.shields.io/badge/Language-C%2B%2B-00599C?style=for-the-badge&logo=cplusplus&logoColor=white" alt="C++">
  <img src="https://img.shields.io/badge/Build-Makefile-orange?style=for-the-badge" alt="Makefile">
</p>

**A parallel computing project demonstrating the performance of GPU-based image processing compared with traditional CPU processing.**

</div>

<div align="center">

| 🚀 GPU Speedup | 🖼️ Image Size | ✅ Pixel Verification | ⚙️ GPU |
|:---:|:---:|:---:|:---:|
| **2.66×** | **1376 × 768** | **100% Match** | **NVIDIA T4** |

<sub>Parallel RGB-to-Grayscale Conversion • CUDA C++ • CPU vs GPU Comparison</sub>

</div>

---

## 📌 Table of Contents

1. [Project Overview](#-1-project-overview)
2. [Problem Statement](#-2-problem-statement)
3. [Project Objectives](#-3-project-objectives)
4. [Key Features](#-4-key-features)
5. [Technologies Used](#-5-technologies-used)
6. [Hardware and Software Requirements](#-6-hardware-and-software-requirements)
7. [Project Architecture](#-7-project-architecture)
8. [Project Directory Structure](#-8-project-directory-structure)
9. [Image Processing Algorithm](#-9-image-processing-algorithm)
10. [CUDA Implementation](#-10-cuda-implementation)
11. [Installation and Setup](#-11-installation-and-setup)
12. [Compilation and Execution](#-12-compilation-and-execution)
13. [Command-Line Arguments](#-13-command-line-arguments)
14. [Input and Output](#-14-input-and-output)
15. [Performance Analysis](#-15-performance-analysis)
16. [Output Verification](#-16-output-verification)
17. [Results and Observations](#-17-results-and-observations)
18. [Limitations](#-18-limitations)
19. [Future Enhancements](#-19-future-enhancements)
20. [Learning Outcomes](#-20-learning-outcomes)
21. [Author Information](#-21-author-information)

---

## 🎯 1. Project Overview

GPU-Accelerated Image Processing Using CUDA is a parallel computing project developed using **CUDA C++**.

The project demonstrates RGB-to-Grayscale image conversion using two different processing approaches:

- **CPU Processing:** Sequential image processing using C++.
- **GPU Processing:** Parallel image processing using NVIDIA CUDA.

The same RGB image is processed using both approaches. Their execution times are measured, and their resulting grayscale images are compared to verify correctness.

The project was developed and executed using **Google Colab with an NVIDIA T4 GPU**.

## ❗ 2. Problem Statement

Traditional CPU-based image processing handles image pixels sequentially, which can become computationally expensive when processing large images.

This project addresses this challenge by implementing parallel image processing using NVIDIA CUDA. By distributing pixel-processing operations across multiple GPU threads, the project demonstrates how GPU parallelism can accelerate computational workloads.

The primary goal is to compare CPU and GPU execution performance while maintaining identical grayscale output.

## 🎯 3. Project Objectives

- Implement RGB-to-Grayscale conversion using C++.
- Develop a CUDA kernel for parallel image processing.
- Understand CUDA threads, blocks, and grids.
- Perform GPU memory allocation and management.
- Implement host-to-device and device-to-host data transfers.
- Measure CPU and GPU execution times.
- Compare processing performance.
- Verify output correctness through pixel-by-pixel comparison.

## ✨ 4. Key Features

| Feature | Description |
|---|---|
| RGB Image Processing | Reads RGB images in PPM format |
| CPU Processing | Performs sequential grayscale conversion |
| GPU Processing | Performs parallel grayscale conversion using CUDA |
| CUDA Kernel | Assigns individual pixels to GPU threads |
| Memory Management | Uses CUDA memory allocation and transfer functions |
| Performance Measurement | Measures CPU and GPU execution times |
| Output Comparison | Compares CPU and GPU grayscale results |
| Verification | Checks whether all output pixels match |
| File Handling | Saves processed images in PGM format |
| Command-Line Support | Accepts input and output file paths |

## 🛠️ 5. Technologies Used

| Technology | Purpose |
|---|---|
| C++ | CPU-side image processing |
| NVIDIA CUDA C++ | GPU parallel processing |
| CUDA Toolkit | CUDA compilation and execution |
| NVCC Compiler | Compiles CUDA source code |
| Google Colab | Development and execution environment |
| NVIDIA T4 GPU | GPU acceleration |
| GNU Make | Build automation |
| GitHub | Source code management and project hosting |

## 💻 6. Hardware and Software Requirements

### Hardware Requirements

- CUDA-compatible NVIDIA GPU.
- Sufficient system memory for image processing.
- Storage space for input and output images.

### Software Requirements

- C++14-compatible compiler.
- NVIDIA CUDA Toolkit.
- NVIDIA GPU drivers.
- NVCC compiler.
- GNU Make.
- Linux or another supported CUDA development environment.

**Google Colab configuration used:**

| Component | Configuration |
|---|---|
| Environment | Google Colab |
| GPU | NVIDIA T4 |
| Programming Language | CUDA C++ |
| Compiler | NVCC |
| Build Tool | Makefile |

## 🏗️ 7. Project Architecture

The application follows a parallel processing architecture in which the same input image is processed through two independent paths.

### Processing Workflow

1. Load the RGB input image.
2. Extract image dimensions and pixel information.
3. Perform grayscale conversion using the CPU.
4. Allocate memory on the GPU.
5. Transfer input image data to GPU memory.
6. Launch the CUDA grayscale kernel.
7. Synchronize GPU execution.
8. Transfer processed image data back to CPU memory.
9. Save both output images.
10. Compare the CPU and GPU outputs.
11. Display execution time and verification results.

## 💻 8. Complete Source Code

### Main.cu – CUDA C++ Implementation

The following source code implements RGB-to-Grayscale conversion using both CPU sequential processing and GPU parallel processing.

<details>
<summary><b>📂 Click to View Complete main.cu Source Code</b></summary>

```cpp
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <string>
#include <cuda_runtime.h>

using namespace std;

struct Pixel {
    unsigned char r;
    unsigned char g;
    unsigned char b;
};

bool readImage(const string& filename, vector<Pixel>& image, int& width, int& height) {
    ifstream file(filename, ios::binary);

    if (!file.is_open()) {
        return false;
    }

    string format;
    file >> format;

    if (format != "P6") {
        return false;
    }

    file >> width >> height;

    int maxValue;
    file >> maxValue;
    file.get();

    image.resize(width * height);

    for (int i = 0; i < width * height; i++) {
        file.read(reinterpret_cast<char*>(&image[i]), 3);
    }

    return file.good() || file.eof();
}

bool saveImage(const string& filename, const vector<unsigned char>& image, int width, int height) {
    ofstream file(filename, ios::binary);

    if (!file.is_open()) {
        return false;
    }

    file << "P5\n" << width << " " << height << "\n255\n";
    file.write(reinterpret_cast<const char*>(image.data()), image.size());

    return file.good();
}

void cpuGrayscale(const vector<Pixel>& input, vector<unsigned char>& output) {
    for (size_t i = 0; i < input.size(); i++) {
        output[i] = static_cast<unsigned char>(
            (299 * input[i].r +
             587 * input[i].g +
             114 * input[i].b + 500) / 1000
        );
    }
}

__global__ void gpuGrayscale(Pixel* input, unsigned char* output, int totalPixels) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < totalPixels) {
        output[index] = static_cast<unsigned char>(
            (299 * input[index].r +
             587 * input[index].g +
             114 * input[index].b + 500) / 1000
        );
    }
}

int main(int argc, char* argv[]) {

    string inputFile = "images/input.ppm";
    string cpuOutput = "results/cpu_output.pgm";
    string gpuOutput = "results/gpu_output.pgm";

    if (argc >= 2) {
        inputFile = argv[1];
    }

    if (argc >= 3) {
        cpuOutput = argv[2];
    }

    if (argc >= 4) {
        gpuOutput = argv[3];
    }

    vector<Pixel> input;
    int width, height;

    if (!readImage(inputFile, input, width, height)) {
        cerr << "Error: Unable to read input image." << endl;
        return 1;
    }

    int totalPixels = width * height;

    vector<unsigned char> cpuResult(totalPixels);
    vector<unsigned char> gpuResult(totalPixels);

    auto cpuStart = chrono::high_resolution_clock::now();

    cpuGrayscale(input, cpuResult);

    auto cpuEnd = chrono::high_resolution_clock::now();

    double cpuTime = chrono::duration<double, milli>(cpuEnd - cpuStart).count();

    Pixel* deviceInput;
    unsigned char* deviceOutput;

    cudaError_t error;

    error = cudaMalloc(&deviceInput, totalPixels * sizeof(Pixel));

    if (error != cudaSuccess) {
        cerr << "CUDA allocation error: " << cudaGetErrorString(error) << endl;
        return 1;
    }

    error = cudaMalloc(&deviceOutput, totalPixels * sizeof(unsigned char));

    if (error != cudaSuccess) {
        cerr << "CUDA allocation error: " << cudaGetErrorString(error) << endl;
        cudaFree(deviceInput);
        return 1;
    }

    auto gpuStart = chrono::high_resolution_clock::now();

    error = cudaMemcpy(deviceInput, input.data(), totalPixels * sizeof(Pixel), cudaMemcpyHostToDevice);

    if (error != cudaSuccess) {
        cerr << "CUDA copy error: " << cudaGetErrorString(error) << endl;
        cudaFree(deviceInput);
        cudaFree(deviceOutput);
        return 1;
    }

    int threadsPerBlock = 256;
    int blocksPerGrid = (totalPixels + threadsPerBlock - 1) / threadsPerBlock;

    gpuGrayscale<<<blocksPerGrid, threadsPerBlock>>>(deviceInput, deviceOutput, totalPixels);

    error = cudaGetLastError();

    if (error == cudaSuccess) {
        error = cudaDeviceSynchronize();
    }

    if (error != cudaSuccess) {
        cerr << "CUDA kernel error: " << cudaGetErrorString(error) << endl;
        cudaFree(deviceInput);
        cudaFree(deviceOutput);
        return 1;
    }

    error = cudaMemcpy(gpuResult.data(), deviceOutput, totalPixels * sizeof(unsigned char), cudaMemcpyDeviceToHost);

    if (error != cudaSuccess) {
        cerr << "CUDA copy error: " << cudaGetErrorString(error) << endl;
        cudaFree(deviceInput);
        cudaFree(deviceOutput);
        return 1;
    }

    auto gpuEnd = chrono::high_resolution_clock::now();

    double gpuTime = chrono::duration<double, milli>(gpuEnd - gpuStart).count();

    cudaFree(deviceInput);
    cudaFree(deviceOutput);

    if (!saveImage(cpuOutput, cpuResult, width, height)) {
        cerr << "Error saving CPU output." << endl;
        return 1;
    }

    if (!saveImage(gpuOutput, gpuResult, width, height)) {
        cerr << "Error saving GPU output." << endl;
        return 1;
    }

    int matchingPixels = 0;

    for (int i = 0; i < totalPixels; i++) {
        if (cpuResult[i] == gpuResult[i]) {
            matchingPixels++;
        }
    }

    cout << "\nGPU-Accelerated Image Processing Using CUDA\n";
    cout << "--------------------------------------------\n";
    cout << "Image Width       : " << width << endl;
    cout << "Image Height      : " << height << endl;
    cout << "Total Pixels      : " << totalPixels << endl;
    cout << "CPU Execution Time: " << cpuTime << " ms" << endl;
    cout << "GPU Execution Time: " << gpuTime << " ms" << endl;
    cout << "Matching Pixels   : " << matchingPixels << "/" << totalPixels << endl;
    cout << "CPU Output        : " << cpuOutput << endl;
    cout << "GPU Output        : " << gpuOutput << endl;

    if (matchingPixels == totalPixels) {
        cout << "Verification      : PASSED" << endl;
    } else {
        cout << "Verification      : FAILED" << endl;
    }

    cout << "--------------------------------------------\n";

    return 0;
}
```

</details>

---
## 🖥️ 9. Execution Output

### Successful Program Execution

```text
GPU-Accelerated Image Processing Using CUDA
--------------------------------------------
Image Width       : 1376
Image Height      : 768
Total Pixels      : 1056768
CPU Execution Time: 12.3012 ms
GPU Execution Time: 1.40394 ms
Matching Pixels   : 1056768/1056768
CPU Output        : results/cpu_output.pgm
GPU Output        : results/gpu_output.pgm
Verification      : PASSED
--------------------------------------------
```

### 📸 Generated Output Files

<img width="1082" height="679" alt="image" src="https://github.com/user-attachments/assets/bba370c3-e828-4087-aee2-c7a0239ff2fd" />

<img width="1083" height="666" alt="image" src="https://github.com/user-attachments/assets/8bc1b9ef-99c9-47b2-9c4c-05f0a46d557c" />

<img width="5400" height="1800" alt="image_comparison" src="https://github.com/user-attachments/assets/17e2bb6a-d301-439e-b0c0-8fe271f0a66b" />


### ✅ Verification Summary

| Parameter | Result |
|---|---:|
| Total Pixels | 1,056,768 |
| Matching Pixels | 1,056,768 |
| Non-Matching Pixels | 0 |
| Verification | PASSED |


## 📂 10. Project Directory Structure

```text
GPU-Accelerated-Image-Processing-Using-CUDA/
│
├── src/
│   └── main.cu
│
├── images/
│   └── input.ppm
│
├── results/
│   ├── cpu_output.pgm
│   ├── gpu_output.pgm
│   └── image_comparison.png
│
├── Makefile
│
└── README.md
```

## Result: 
Both CPU and GPU implementations successfully generated identical grayscale pixel values. 
