# WorldForge -- Libraries, Versions & Technologies

## 1. Core libraries and versions

  -------------------------------------------------------------------------
  Library                :Version            :Used for
  -------------------- ---------------- -----------------------------------
  Python               	:3.11 or 3.12     	:Main programming language

  PyTorch (torch)      	:2.15.0           	:Tensors, model loading, inference,
                                        optimization

  torchvision         	: Matches the      	:Image transforms and utilities
                       torch release    
                       (pip installs it 
                       automatically)   

  Hugging Face         	:0.43.0           	:Diffusion pipelines, DDIM scheduler
  Diffusers                             experiments

  Gymnasium            	:1.4.0            	:Standard simulation API: reset(),
                                        step(), render()

  FastAPI              	:0.165.1          	:Model API for frontend
  
  -------------------------------------------------------------------------

## 2. Supporting libraries

  -----------------------------------------------------------------------
	Library                      :Used for
  -------------------------- --------------------------------------------
  transformers               	:Required by many Diffusers pipelines

  accelerate                 	:Device placement and memory-efficient
                             loading

  safetensors                	:Loading .safetensors model checkpoints from
                             Member 2

  NumPy                      	:Arrays, reshaping, frame handling

  Pillow                     	:Reading and saving images

  OpenCV (opencv-python)     	:Frame handling, optical flow, writing the
                             30-frame test video

  Uvicorn                    :Server that runs the FastAPI app

  websockets                 :Streaming generated frames to the frontend
  
  Pydantic                   :Request and response validation (JSON)

  -----------------------------------------------------------------------

## 3. Evaluation and benchmarking libraries

  -----------------------------------------------------------------------
  Library             :Used for
  ----------------- -----------------------------------------------------
  TorchMetrics      	:SSIM, PSNR and other metrics on tensors

  LPIPS             	:Perceptual similarity between frames

  scikit-image      	:SSIM and PSNR on NumPy images

  Matplotlib        	:Graphs for the benchmark report

  psutil            	:CPU and RAM monitoring

  pytest            	:Testing the Gymnasium environment and API
  
  -----------------------------------------------------------------------

## 4. Technologies and concepts by phase

  -----------------------------------------------------------------------
  Phase                               :Technologies and concepts
  --------------------------------- -------------------------------------
  1\. Python and PyTorch            	:Python, NumPy, PyTorch tensors,
                                    model.eval(), torch.inference_mode(),
                                    torch.load(), CPU vs GPU, MPS backend

  2\. Diffusion and DDIM            	:Forward and reverse diffusion, DDPM,
                                    DDIM, noise prediction, sampling-step
                                    reduction (50 / 25 / 15 / 10 / 5),
                                    Diffusers schedulers

  3\. Knowledge distillation        	:Teacher-student models, soft targets,
                                    distillation loss, model compression

  4\. Temporal consistency and      	:SSIM, PSNR, LPIPS, optical flow,
  evaluation                        frame interpolation, action
                                    consistency, 30-frame test sequence

  5\. Benchmarking and optimization 	:FPS, latency, VRAM, mixed precision
                                    (float16 / bfloat16), PyTorch
                                    profiler, batch processing, psutil

  6\. Gymnasium integration         	:gymnasium.Env, observation space,
                                    action space, reset(), step(),
                                    render()

  7\. Integration and testing       	:FastAPI, REST API, JSON, WebSockets,
                                    Git and GitHub, pytest
                                    
  -----------------------------------------------------------------------

## 5. Tools and platforms

  -----------------------------------------------------------------------
  Tool                  	:Purpose
  --------------------- -------------------------------------------------
  VS Code               	:Code editor

  Jupyter Notebook      	:Experiments and quick plots

  Hugging Face Hub      	:Downloading small pretrained models for practice
  
  -----------------------------------------------------------------------
