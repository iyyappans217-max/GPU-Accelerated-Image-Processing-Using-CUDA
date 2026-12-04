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

## 📂 8. Project Directory Structure

Main.cu
```
%%writefile src/main.cu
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

## Output:
```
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
### File Description

| File | Description |
|---|---|
| `main.cu` | Main CUDA C++ implementation |
| `input.ppm` | Original RGB input image |
| `cpu_output.pgm` | Grayscale image generated using CPU |
| `gpu_output.pgm` | Grayscale image generated using CUDA GPU |
| `image_comparison.png` | Visual comparison of original and processed images |
| `Makefile` | Compilation and execution automation |
| `README.md` | Project documentation |

## 🧮 9. Image Processing Algorithm

The project converts RGB pixels into grayscale pixels using a weighted average of the red, green, and blue channels.

### Mathematical Formula

\[
Gray = \frac{299R + 587G + 114B + 500}{1000}
\]

Where:

- **R** – Red channel intensity.
- **G** – Green channel intensity.
- **B** – Blue channel intensity.
- **Gray** – Resulting grayscale intensity.

The calculation uses integer arithmetic with rounding.

Both CPU and GPU implementations use the same formula to maintain output consistency.

### Algorithm Steps

1. Read the RGB image.
2. Obtain the total number of pixels.
3. Calculate grayscale intensity for every pixel.
4. Execute the calculation sequentially on CPU.
5. Execute the calculation in parallel on GPU.
6. Store the grayscale results.
7. Compare both outputs.

## ⚡ 10. CUDA Implementation

The GPU implementation uses CUDA kernels to distribute image-processing operations across multiple GPU threads.

### Thread Indexing

Each CUDA thread calculates its global pixel index using:

```cpp
int index = blockIdx.x * blockDim.x + threadIdx.x;
```

Each valid thread processes one pixel.

### Thread Configuration

| Parameter | Value |
|---|---:|
| Threads per Block | 256 |
| Total Pixels | 1,056,768 |
| Blocks per Grid | Calculated dynamically |

The grid size is calculated using:

```cpp
int blocksPerGrid = (totalPixels + threadsPerBlock - 1) / threadsPerBlock;
```

### CUDA Functions Used

| CUDA Function | Purpose |
|---|---|
| `cudaMalloc()` | Allocates memory on the GPU |
| `cudaMemcpy()` | Transfers image data between CPU and GPU |
| `cudaDeviceSynchronize()` | Synchronizes GPU execution |
| `cudaGetLastError()` | Checks CUDA kernel launch errors |
| `cudaFree()` | Releases GPU memory |

### Memory Transfer Workflow

```text
       CPU Host Memory
              |
              |
      cudaMemcpy()
              |
              v
        GPU Device Memory
              |
              |
        CUDA Kernel
              |
              v
       Processed GPU Data
              |
              |
      cudaMemcpy()
              |
              v
       CPU Host Memory
```

## 📥 11. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/iyyappans217-max/GPU-Accelerated-Image-Processing-Using-CUDA.git
```

### Step 2: Navigate to the Project

```bash
cd GPU-Accelerated-Image-Processing-Using-CUDA
```

### Step 3: Verify CUDA Installation

```bash
nvcc --version
```

### Step 4: Verify GPU Availability

```bash
nvidia-smi
```

### Step 5: Prepare the Input Image

Place the input image inside:

```text
images/input.ppm
```

The program currently supports binary PPM (`P6`) input images with a maximum channel value of 255.

JPG and PNG images must be converted to PPM before execution.

## ⚙️ 12. Compilation and Execution

### Using Makefile

**Compile the project:**

```bash
make
```

**Execute the project:**

```bash
make run
```

**Clean generated files:**

```bash
make clean
```

### Using NVCC Directly

Compile:

```bash
nvcc -O2 -std=c++14 src/main.cu -o image_processing
```

Execute:

```bash
mkdir -p results
./image_processing
```

### Expected Output

```text
GPU-Accelerated Image Processing Using CUDA
--------------------------------------------
Image Width       : 1376
Image Height      : 768
Total Pixels      : 1056768
CPU Execution Time: XX ms
GPU Execution Time: XX ms
Matching Pixels   : 1056768/1056768
CPU Output        : results/cpu_output.pgm
GPU Output        : results/gpu_output.pgm
Verification      : PASSED
--------------------------------------------
```

*Execution times vary depending on the GPU and runtime conditions.*

## 🖥️ 13. Command-Line Arguments

The program supports command-line arguments to specify the input and output file paths.

### Syntax

```bash
./image_processing [input_image] [cpu_output] [gpu_output]
```

### Default Configuration

| Argument | Default Path |
|---|---|
| Input Image | `images/input.ppm` |
| CPU Output | `results/cpu_output.pgm` |
| GPU Output | `results/gpu_output.pgm` |

### Custom Execution Example

```bash
./image_processing images/input.ppm results/cpu.pgm results/gpu.pgm
```

This allows users to process different input images and specify custom output locations.

## 🖼️ 14. Input and Output

### Original RGB Input Image: 

<img width="1376" height="768" alt="Gemini_Generated_Image_aq6na2aq6na2aq6n" src="https://github.com/user-attachments/assets/2cfd2f79-935b-4f0f-9821-31b349f42c77" />


### Image Processing Comparison

The following comparison demonstrates the original RGB image and the grayscale results produced by both CPU and GPU processing.

![CPU and GPU Image Comparison](results/image_comparison.png)

### Generated Output Files





## 📊 15. Performance Analysis

The following measurements were obtained during one successful execution using Google Colab and an NVIDIA T4 GPU.

### Execution Results

| Parameter | CPU | GPU |
|---|---:|---:|
| Image Width | 1376 | 1376 |
| Image Height | 768 | 768 |
| Total Pixels | 1,056,768 | 1,056,768 |
| Execution Time | 3.45411 ms | 1.30025 ms |
| Processing Type | Sequential | Parallel |

### Performance Speedup
### ⚡ Speedup Calculation

The speedup is calculated by dividing the CPU execution time by the GPU execution time.

**Formula:**

\[
\text{Speedup} = \frac{\text{CPU Execution Time}}{\text{GPU Execution Time}}
\]

**Calculation:**

\[
\text{Speedup} = \frac{3.45411\text{ ms}}{1.30025\text{ ms}}
\]

**Final Result:**

\[
\boxed{\text{Speedup} \approx 2.66\times}
\]

The GPU implementation achieved approximately **2.66× speedup** compared to the CPU implementation.
**Observation:** In this recorded execution, GPU processing completed approximately 2.66 times faster than CPU processing.

> **Note:** CPU timing measures the grayscale conversion loop, whereas GPU timing includes host-to-device transfer, kernel execution, synchronization, and device-to-host transfer. Execution times can vary across runs and hardware configurations. This result is an observation from one run, not a guaranteed performance improvement.

## ✅ 16. Output Verification

The project verifies the correctness of the CPU and GPU implementations by comparing every grayscale pixel.

### Verification Results

| Verification Parameter | Result |
|---|---|
| Total Pixels | 1,056,768 |
| Matching Pixels | 1,056,768 |
| Non-Matching Pixels | 0 |
| Verification Status | PASSED |

### Successful Execution

```text
Matching Pixels   : 1056768/1056768
Verification      : PASSED
```

The successful verification confirms that both implementations generated identical grayscale pixel values for the tested input image.

## 📈 17. Results and Observations

The project successfully demonstrates RGB-to-Grayscale conversion using both CPU and CUDA GPU processing.

The observations are:

- CPU processing performs pixel conversion sequentially.
- GPU processing distributes pixel calculations across multiple CUDA threads.
- CUDA memory allocation and data transfer were successfully performed.
- Both implementations generated identical grayscale outputs.
- GPU processing showed a performance advantage in the recorded experiment.
- Pixel-by-pixel verification confirmed output correctness.

## ⚠️ 18. Limitations

- The current implementation supports binary PPM (`P6`) input images.
- JPG and PNG files require conversion before processing.
- The project currently implements RGB-to-Grayscale conversion only.
- Execution performance depends on image dimensions and available GPU hardware.
- The current CPU and GPU timing measurements cover different processing scopes.

## 🔮 19. Future Enhancements

The project can be extended with the following features:

- Direct JPG and PNG image support.
- Image resizing using CUDA.
- Image filtering and sharpening.
- Edge detection using parallel processing.
- Gaussian blur implementation.
- Comparison of different CUDA block sizes.
- Performance analysis with larger image datasets.
- Average execution-time measurement across multiple runs.
- CUDA streams and asynchronous memory transfers.

## 📚 20. Learning Outcomes

Through this project, I gained practical experience in:

- CUDA C++ programming.
- GPU parallel computing.
- CUDA kernel development.
- Thread, block, and grid organization.
- GPU memory allocation.
- Host-to-device and device-to-host data transfers.
- GPU synchronization.
- Performance measurement.
- CPU and GPU comparison.
- Makefile-based compilation and execution.

## 👨‍💻 21. Author Information

<div align="center">

### IYYAPPAN S

**II Year – B.Tech Artificial Intelligence and Data Science**

Saveetha Engineering College, Chennai

**Project:** GPU-Accelerated Image Processing Using CUDA

---

*Exploring Parallel Computing Through Practical CUDA Development.*

</div>

---

<div align="center">

### ⭐ Thank You for Visiting!

**GPU-Accelerated Image Processing Using CUDA**

</div>
