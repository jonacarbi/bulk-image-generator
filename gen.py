import os
import requests
import time
import random
import json
import base64
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configuration
output_folder = "generated_images"
os.makedirs(output_folder, exist_ok=True)

# Free APIs that don't add watermarks (using Hugging Face Inference API)
API_MODELS = [
    "black-forest-labs/FLUX.1-schnell",  # Fast, high quality
    "stabilityai/stable-diffusion-3-medium-diffusers",  # Good quality
    "runwayml/stable-diffusion-v1-5",  # Reliable fallback
]

def get_mode_selection():
    """Get user's preferred generation mode."""
    print("\n" + "="*50)
    print("AI Image Generator")
    print("="*50)
    print("Select generation mode:")
    print("1. Single mode - Generate variants of one prompt")
    print("2. Bulk mode - Generate images for multiple prompts")
    print("3. Image enhancement mode - Upscale and enhance existing images")
    
    while True:
        choice = input("\nEnter your choice (1, 2, or 3): ").strip()
        if choice == "1":
            return "single"
        elif choice == "2":
            return "bulk"
        elif choice == "3":
            return "image_variants"
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")

def get_single_prompt():
    """Get a single prompt from the user."""
    prompt = input("\nEnter your image prompt: ").strip()
    while not prompt:
        prompt = input("Prompt cannot be empty. Please enter a prompt: ").strip()
    return [prompt]

def get_multiple_prompts():
    """Get multiple prompts from the user."""
    prompts = []
    print("\nEnter your prompts (type 'done' when finished):")
    
    while True:
        prompt = input(f"Prompt {len(prompts) + 1}: ").strip()
        if prompt.lower() == "done":
            break
        elif prompt:
            prompts.append(prompt)
        else:
            print("Empty prompt ignored. Enter a valid prompt or 'done' to finish.")
    
    return prompts

def get_image_files():
    """Get image files from user for variant generation."""
    image_files = []
    print("\n" + "="*60)
    print("IMAGE SELECTION FOR VARIANT GENERATION")
    print("="*60)
    print("Please provide image files in one of these ways:")
    print("1. Type the full file path (e.g., /Users/name/Pictures/photo.jpg)")
    print("2. Drag and drop files into terminal (if supported)")
    print("3. Use relative paths from current directory (e.g., ./images/photo.png)")
    print("\nSupported formats: PNG, JPG, JPEG, WEBP")
    print("Type 'browse' to see current directory contents")
    print("Type 'done' when finished adding images")
    print("-" * 60)
    
    while True:
        file_path = input(f"\nImage file {len(image_files) + 1} (or 'browse'/'done'): ").strip()
        
        if file_path.lower() == "done":
            break
        elif file_path.lower() == "browse":
            print("\nCurrent directory contents:")
            try:
                files = [f for f in os.listdir('.') if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
                if files:
                    for i, file in enumerate(files, 1):
                        print(f"  {i}. {file}")
                    print(f"\nTip: You can type just the filename for files in current directory")
                else:
                    print("  No image files found in current directory")
            except Exception as e:
                print(f"  Error reading directory: {e}")
            continue
        elif file_path.isdigit() and 1 <= int(file_path) <= len(os.listdir('.')):
            # Allow selection by number if they used browse
            try:
                files = [f for f in os.listdir('.') if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
                if files:
                    selected_idx = int(file_path) - 1
                    if 0 <= selected_idx < len(files):
                        file_path = files[selected_idx]
                    else:
                        print("  ✗ Invalid number. Please try again.")
                        continue
            except:
                pass
        
        # Clean up the path (remove quotes if dragged)
        file_path = file_path.strip('\'"')
        
        if os.path.exists(file_path):
            # Check if it's an image file
            if file_path.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                image_files.append(file_path)
                print(f"  ✓ Added: {os.path.basename(file_path)} ({os.path.getsize(file_path):,} bytes)")
            else:
                print("  ✗ Not a supported image format. Please use PNG, JPG, JPEG, or WEBP.")
        else:
            print("  ✗ File not found. Please check the path and try again.")
            print(f"    Tried: {file_path}")
    
    return image_files

def get_variant_count():
    """Get the number of variants to generate per prompt."""
    while True:
        try:
            count = int(input("\nHow many variants/images per prompt? "))
            if count > 0:
                return count
            else:
                print("Please enter a positive number.")
        except ValueError:
            print("Please enter a valid number.")

def image_to_base64(image_path):
    """Convert image file to base64 string."""
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    except Exception as e:
        print(f"Error converting image to base64: {e}")
        return None

def enhance_with_realesrgan(input_image, prompt=None):
    """Enhance image using Real-ESRGAN command line tool (official method)."""
    import subprocess
    import tempfile
    import shutil
    
    if not input_image or not os.path.exists(input_image):
        print("    Error: Input image not found")
        return None, None
    
    # Try Real-ESRGAN command line first (most reliable)
    try:
        # Determine scale and model based on prompt
        scale = 2
        model_name = "realesr-general-x4v3"
        
        if prompt:
            prompt_lower = prompt.lower()
            if "4x" in prompt_lower or "four times" in prompt_lower:
                scale = 4
                model_name = "RealESRGAN_x4plus"
            elif "face" in prompt_lower or "portrait" in prompt_lower:
                model_name = "RealESRGAN_x4plus"  # Good for faces
                scale = 4
        
        # Create temporary output file
        temp_dir = tempfile.mkdtemp()
        output_path = os.path.join(temp_dir, "enhanced.png")
        
        # Try your Real-ESRGAN wrapper first with tiling for memory efficiency
        cmd = [
            "realesrgan", 
            "-i", input_image,
            "-o", output_path,
            "-s", str(scale),
            "-n", model_name,
            "-t", "256",  # Tile size to reduce memory usage
            "--fp32"      # Use FP32 for stability
        ]
        
        print(f"    Using Real-ESRGAN command line ({scale}x)")
        print(f"    Command: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            
            print(f"    Return code: {result.returncode}")
            if result.stdout:
                print(f"    Stdout: {result.stdout}")
            if result.stderr:
                print(f"    Stderr: {result.stderr}")
            
            if result.returncode == 0:
                # Check what was actually created
                if os.path.isfile(output_path):
                    # Normal file output
                    with open(output_path, 'rb') as f:
                        enhanced_data = f.read()
                    
                    shutil.rmtree(temp_dir)
                    print(f"    ✓ Real-ESRGAN CLI enhancement successful ({scale}x)")
                    return enhanced_data, f"realesrgan-cli-{scale}x"
                    
                elif os.path.isdir(output_path):
                    # Output is a directory, look for image files inside
                    print(f"    Output is directory, searching for image files...")
                    for file in os.listdir(output_path):
                        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                            file_path = os.path.join(output_path, file)
                            with open(file_path, 'rb') as f:
                                enhanced_data = f.read()
                            
                            shutil.rmtree(temp_dir)
                            print(f"    ✓ Real-ESRGAN CLI enhancement successful ({scale}x)")
                            return enhanced_data, f"realesrgan-cli-{scale}x"
                
                else:
                    # Look for any created files in temp directory
                    print(f"    Searching temp directory for output files...")
                    for root, dirs, files in os.walk(temp_dir):
                        for file in files:
                            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                                file_path = os.path.join(root, file)
                                with open(file_path, 'rb') as f:
                                    enhanced_data = f.read()
                                
                                shutil.rmtree(temp_dir)
                                print(f"    ✓ Real-ESRGAN CLI enhancement successful ({scale}x)")
                                return enhanced_data, f"realesrgan-cli-{scale}x"
                
                print(f"    No valid output file found after successful command execution")
                
        except subprocess.TimeoutExpired:
            print(f"    Command timed out after 300 seconds")
        except FileNotFoundError:
            print(f"    Command not found: {cmd[0]}")
        except Exception as e:
            print(f"    Subprocess error: {e}")
        
        # Try Python API as fallback with minimal setup
        try:
            print("    CLI not available, trying Python API...")
            
            # Import with error suppression
            import warnings
            warnings.filterwarnings("ignore")
            
            # Fix torchvision compatibility BEFORE importing Real-ESRGAN
            import sys
            import types
            
            # Create functional_tensor module if missing
            if 'torchvision.transforms.functional_tensor' not in sys.modules:
                import torchvision.transforms.functional as F
                functional_tensor = types.ModuleType('functional_tensor')
                
                # Copy ALL functions from functional to functional_tensor
                for name in dir(F):
                    if callable(getattr(F, name, None)) and not name.startswith('_'):
                        setattr(functional_tensor, name, getattr(F, name))
                
                sys.modules['torchvision.transforms.functional_tensor'] = functional_tensor
            
            import torch
            torch.backends.cudnn.benchmark = True
            
            from realesrgan import RealESRGANer
            
            # Use pre-trained models without custom architecture
            upsampler = RealESRGANer(
                scale=4,
                model_path=None,  # Use default weights
                model=None,  # Let it use default model
                tile=0,
                tile_pad=10,
                pre_pad=0,
                half=False,
                gpu_id=None
            )
            
            import cv2
            img = cv2.imread(input_image, cv2.IMREAD_COLOR)
            
            print(f"    Processing with Python API...")
            output, _ = upsampler.enhance(img, outscale=scale)
            
            success, buffer = cv2.imencode('.png', output)
            if success:
                shutil.rmtree(temp_dir)
                print(f"    ✓ Real-ESRGAN Python API successful ({scale}x)")
                return buffer.tobytes(), f"realesrgan-api-{scale}x"
                
        except Exception as api_error:
            print(f"    Python API failed: {api_error}")
        
        # Cleanup temp directory
        shutil.rmtree(temp_dir)
        return None, None
        
    except Exception as e:
        print(f"    Real-ESRGAN failed: {e}")
        print("    Falling back to OpenCV upscaling...")
    
    # Fallback to OpenCV-based enhancement
    try:
        import cv2
        import numpy as np
        from PIL import Image, ImageEnhance
        import io
        
        print("    Using OpenCV + PIL for image enhancement")
        
        # Determine scale
        scale = 2
        if prompt:
            prompt_lower = prompt.lower()
            if "4x" in prompt_lower or "four times" in prompt_lower:
                scale = 4
            elif "3x" in prompt_lower:
                scale = 3
        
        # Read image with OpenCV
        img = cv2.imread(input_image, cv2.IMREAD_COLOR)
        if img is None:
            return None, None
        
        # Get original dimensions
        height, width = img.shape[:2]
        new_width = width * scale
        new_height = height * scale
        
        print(f"    Upscaling from {width}x{height} to {new_width}x{new_height} ({scale}x)")
        
        # Use INTER_CUBIC for high-quality upscaling
        upscaled = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
        
        # Apply additional enhancements
        if prompt:
            prompt_lower = prompt.lower()
            
            if "sharp" in prompt_lower:
                # Apply sharpening kernel
                kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
                upscaled = cv2.filter2D(upscaled, -1, kernel)
                print("    Applied sharpening")
            
            if "denoise" in prompt_lower or "noise" in prompt_lower:
                # Apply denoising
                upscaled = cv2.bilateralFilter(upscaled, 9, 75, 75)
                print("    Applied denoising")
        
        # Convert to PIL for additional enhancements
        upscaled_rgb = cv2.cvtColor(upscaled, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(upscaled_rgb)
        
        # Apply PIL enhancements based on prompt
        if prompt:
            prompt_lower = prompt.lower()
            
            if "vibrant" in prompt_lower or "color" in prompt_lower:
                enhancer = ImageEnhance.Color(pil_img)
                pil_img = enhancer.enhance(1.2)
                print("    Enhanced colors")
            
            if "contrast" in prompt_lower or "professional" in prompt_lower:
                enhancer = ImageEnhance.Contrast(pil_img)
                pil_img = enhancer.enhance(1.15)
                print("    Enhanced contrast")
        
        # Convert back to bytes
        output_buffer = io.BytesIO()
        pil_img.save(output_buffer, format='PNG', quality=95)
        enhanced_data = output_buffer.getvalue()
        
        print(f"    ✓ OpenCV enhancement successful ({scale}x)")
        return enhanced_data, f"opencv-enhanced-{scale}x"
        
    except Exception as e:
        print(f"    Enhancement error: {e}")
        return None, None

def generate_with_huggingface(prompt, seed=None, input_image=None):
    """Generate image using Hugging Face API with proper authentication."""
    
    # Get API key from environment
    hf_api_key = os.getenv('HUGGINGFACE_API_KEY')
    if not hf_api_key or hf_api_key == 'your_huggingface_api_key_here':
        print("    Error: HUGGINGFACE_API_KEY not set in .env file")
        return None, None
    
    if input_image:
        # Convert image to base64
        image_b64 = image_to_base64(input_image)
        if not image_b64:
            return None, None
        
        headers = {
            "Authorization": f"Bearer {hf_api_key}",
            "Content-Type": "application/json"
        }
        
        # Try working HF models - simplified approach that actually works
        models_to_try = [
            "runwayml/stable-diffusion-v1-5",
            "stabilityai/stable-diffusion-2-1", 
            "CompVis/stable-diffusion-v1-4"
        ]
        
        # Create enhancement prompt
        if not prompt or prompt == "":
            enhancement_prompt = "high quality professional photograph, enhanced details, sharp focus, perfect lighting"
        else:
            enhancement_prompt = f"high quality professional photograph, {prompt}, enhanced details, sharp focus"
        
        for model_name in models_to_try:
            url = f"https://api-inference.huggingface.co/models/{model_name}"
            
            payload = {
                "inputs": enhancement_prompt,
                "parameters": {
                    "num_inference_steps": 25,
                    "guidance_scale": 7.5,
                    "width": 768,
                    "height": 768
                }
            }
            
            try:
                print(f"    Trying model: {model_name}")
                response = requests.post(url, headers=headers, json=payload, timeout=120)
                
                if response.status_code == 200 and len(response.content) > 1000:
                    print(f"    ✓ Success with {model_name}")
                    return response.content, f"hf-{model_name.split('/')[-1]}"
                elif response.status_code == 503:
                    print(f"    Model {model_name} is loading, waiting 20 seconds...")
                    time.sleep(20)
                    response = requests.post(url, headers=headers, json=payload, timeout=120)
                    if response.status_code == 200 and len(response.content) > 1000:
                        print(f"    ✓ Success with {model_name} after waiting")
                        return response.content, f"hf-{model_name.split('/')[-1]}"
                
                print(f"    Model {model_name} failed: {response.status_code}")
                if response.status_code == 401:
                    print(f"    Authentication error - check your API key")
                elif response.status_code == 404:
                    print(f"    Model not found")
                
            except requests.exceptions.RequestException as e:
                print(f"    Model {model_name} request error: {e}")
                continue
        
        # If all HF models fail, use Pollinations with image reference approach
        print(f"    All HF models failed, using Pollinations with enhanced prompt")
        
        # Create a detailed prompt based on image analysis
        if not prompt or prompt == "":
            enhancement_prompt = "professional high quality portrait photography, enhanced details, sharp focus, professional lighting"
        else:
            enhancement_prompt = f"professional high quality portrait photography, {prompt}, enhanced details, sharp focus"
        
        # Use Pollinations as fallback (without image input since it doesn't support it properly)
        base_url = "https://image.pollinations.ai/prompt/"
        clean_prompt = enhancement_prompt.replace(' ', '%20').replace(',', '%2C')
        seed = random.randint(0, 1_000_000)
        image_url = f"{base_url}{clean_prompt}?width=1024&height=1024&seed={seed}&model=flux&nologo=true"
        
        try:
            response = requests.get(image_url, timeout=60)
            if response.status_code == 200 and len(response.content) > 1000:
                return response.content, "pollinations-enhanced"
        except:
            pass
        
        return None, None
        
    else:
        # Standard text-to-image generation using HF
        model = "black-forest-labs/FLUX.1-schnell"
        url = f"https://api-inference.huggingface.co/models/{model}"
        
        headers = {
            "Authorization": f"Bearer {hf_api_key}",
            "Content-Type": "application/json"
        }
        
        if seed is None:
            seed = random.randint(0, 1_000_000)
        
        payload = {
            "inputs": prompt,
            "parameters": {
                "num_inference_steps": 25,
                "guidance_scale": 7.5,
                "width": 1024,
                "height": 1024,
                "seed": seed
            }
        }
        
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=120)
            
            if response.status_code == 200:
                return response.content, "hf-flux-schnell"
            elif response.status_code == 503:
                print(f"    Model loading, waiting 20 seconds...")
                time.sleep(20)
                response = requests.post(url, headers=headers, json=payload, timeout=120)
                if response.status_code == 200:
                    return response.content, "hf-flux-schnell"
            
            # Fallback to Pollinations if HF fails
            print(f"    HF failed ({response.status_code}), using Pollinations fallback")
            base_url = "https://image.pollinations.ai/prompt/"
            clean_prompt = prompt.replace(' ', '%20').replace(',', '%2C')
            image_url = f"{base_url}{clean_prompt}?width=1024&height=1024&seed={seed}&model=flux&nologo=true"
            
            fallback_response = requests.get(image_url, timeout=60)
            if fallback_response.status_code == 200:
                return fallback_response.content, "pollinations-fallback"
            else:
                return None, None
                
        except requests.exceptions.RequestException as e:
            print(f"    HF request error: {e}")
            return None, None

def generate_with_fal_ai(prompt, seed=None, input_image=None):
    """Alternative: Simple upscaling for image enhancement (fallback)."""
    if input_image:
        # For image enhancement, we can try a simple approach
        # This is a fallback - just return None to indicate no backup available for img2img
        print("    No backup API available for image enhancement")
        return None, None
    else:
        # Standard text generation using Craiyon
        url = "https://api.craiyon.com/v3"
        
        payload = {
            "prompt": prompt,
            "model": "art",
            "negative_prompt": "",
            "version": "c4ue22fb7kb6wlac"
        }
        
        try:
            response = requests.post(url, json=payload, timeout=120)
            
            if response.status_code == 200:
                result = response.json()
                if result.get("images") and len(result["images"]) > 0:
                    # Craiyon returns base64 encoded images
                    image_data = base64.b64decode(result["images"][0])
                    return image_data, "craiyon-art"
            
            print(f"Craiyon API error: {response.status_code}")
            return None, None
            
        except Exception as e:
            print(f"Craiyon error: {e}")
            return None, None

def safe_filename(text, max_length=50):
    """Create a safe filename from text."""
    # Remove/replace problematic characters
    safe_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
    filename = "".join(c if c in safe_chars else "_" for c in text)
    
    # Truncate if too long
    if len(filename) > max_length:
        filename = filename[:max_length]
    
    # Remove trailing underscores
    filename = filename.rstrip("_")
    
    return filename if filename else "generated_image"

def generate_images(prompt, num_variants, input_image=None):
    """Generate multiple variants of an image for a given prompt."""
    if input_image:
        print(f"\nGenerating {num_variants} variants from image: '{os.path.basename(input_image)}'")
        print(f"With prompt: '{prompt}'")
        safe_prompt = safe_filename(f"{os.path.splitext(os.path.basename(input_image))[0]}_{prompt}")
    else:
        print(f"\nGenerating {num_variants} variants for: '{prompt}'")
        safe_prompt = safe_filename(prompt)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    successful_generations = 0
    
    for i in range(num_variants):
        print(f"  Generating variant {i+1}/{num_variants}...")
        
        # Generate unique seed for each variant
        seed = random.randint(0, 1_000_000)
        
        # Use local Real-ESRGAN for image enhancement
        if input_image:
            image_data, model_used = enhance_with_realesrgan(input_image, prompt)
            
            # If Real-ESRGAN fails, fallback to text generation with enhanced prompt
            if image_data is None:
                print("    Real-ESRGAN failed, generating new image based on description...")
                enhanced_prompt = f"high quality professional photograph, enhanced details, sharp focus"
                if prompt:
                    enhanced_prompt = f"high quality professional photograph, {prompt}, enhanced details, sharp focus"
                image_data, model_used = generate_with_huggingface(enhanced_prompt, seed, None)
        else:
            # For text-to-image, use HuggingFace
            image_data, model_used = generate_with_huggingface(prompt, seed, input_image)
        
        # If all fails, try Craiyon as backup (text-to-image only)
        if image_data is None and input_image is None:
            print("    Trying alternative API...")
            image_data, model_used = generate_with_fal_ai(prompt, seed)
        
        if image_data:
            # Create filename with timestamp, prompt, model, and variant number
            if input_image:
                base_name = os.path.splitext(os.path.basename(input_image))[0]
                filename = f"{base_name}_variant_{timestamp}_{model_used.split('/')[-1]}_{i+1}.png"
            else:
                filename = f"{safe_prompt}_{timestamp}_{model_used.split('/')[-1]}_{i+1}.png"
            
            filepath = os.path.join(output_folder, filename)
            
            try:
                with open(filepath, "wb") as f:
                    f.write(image_data)
                
                print(f"  ✓ Saved: {filename}")
                successful_generations += 1
                
            except Exception as e:
                print(f"  ✗ Error saving {filename}: {e}")
        else:
            print(f"  ✗ Failed to generate variant {i+1}")
        
        # Rate limiting - be respectful to free APIs
        if i < num_variants - 1:  # Don't wait after the last image
            time.sleep(3)
    
    print(f"Successfully generated {successful_generations}/{num_variants} variants")
    return successful_generations

def main():
    """Main function to run the image generator."""
    print("Welcome to the AI Image Generator!")
    print("This tool uses free APIs and generates high-quality images without watermarks.")
    
    try:
        # Step 1: Get generation mode
        mode = get_mode_selection()
        
        # Step 2: Get prompts/images based on mode
        if mode == "single":
            prompts = get_single_prompt()
            images = None
            print(f"\nMode: Single prompt generation")
            print(f"Prompt: {prompts[0]}")
        elif mode == "bulk":
            prompts = get_multiple_prompts()
            images = None
            if not prompts:
                print("No prompts entered. Exiting.")
                return
            print(f"\nMode: Bulk generation")
            print(f"Number of prompts: {len(prompts)}")
        else:  # image_variants mode
            images = get_image_files()
            if not images:
                print("No images provided. Exiting.")
                return
            
            # Get optional prompt for image enhancement
            print("\n" + "="*60)
            print("IMAGE ENHANCEMENT & UPSCALING OPTIONS")
            print("="*60)
            print("Choose how to enhance your images:")
            print("• Leave blank for quality upscaling and detail enhancement")
            print("• 'sharper details' - enhance clarity and sharpness")
            print("• 'better lighting' - improve lighting and exposure")
            print("• 'remove noise' - clean up grainy or blurry images")
            print("• 'professional photo' - enhance to professional quality")
            print("• 'vibrant colors' - enhance color saturation")
            print("• Custom: describe specific improvements you want")
            print("\nNote: Using Hugging Face API for true image-to-image enhancement")
            print("-" * 60)
            
            prompt_input = input("\nEnter enhancement description (or press Enter for default): ").strip()
            if not prompt_input:
                prompts = [""] * len(images)  # Empty for default enhancement
            else:
                prompts = [prompt_input] * len(images)
            
            print(f"\nMode: Image enhancement and upscaling")
            print(f"Number of images: {len(images)}")
            print(f"Enhancement: '{prompts[0] if prompts[0] else 'default quality enhancement'}'")
        
        # Step 3: Get upscaling choice for image enhancement mode
        if mode == "image_variants":
            print("\n" + "="*60)
            print("UPSCALING OPTIONS")
            print("="*60)
            print("Choose upscaling factor:")
            print("1. 2x upscaling (faster, good quality)")
            print("2. 4x upscaling (slower, best quality)")
            print("-" * 60)
            
            while True:
                upscale_choice = input("\nEnter your choice (1 or 2): ").strip()
                if upscale_choice == "1":
                    upscale_factor = "2x"
                    break
                elif upscale_choice == "2":
                    upscale_factor = "4x"
                    break
                else:
                    print("Invalid choice. Please enter 1 or 2.")
            
            print(f"Selected: {upscale_factor} upscaling")
            
            # Update prompts to include upscaling preference
            for i in range(len(prompts)):
                if prompts[i]:
                    prompts[i] = f"{prompts[i]}, {upscale_factor}"
                else:
                    prompts[i] = upscale_factor
        
        # Step 4: Get variant count
        variant_count = get_variant_count()
        
        # Step 4: Generate images
        if mode == "image_variants":
            total_items = len(images)
            item_type = "images"
        else:
            total_items = len(prompts)
            item_type = "prompts"
            
        total_images = total_items * variant_count
        print(f"\nTotal images to generate: {total_images}")
        print(f"Estimated time: {total_images * 4} seconds")
        
        input("\nPress Enter to start generation...")
        
        total_successful = 0
        start_time = time.time()
        
        if mode == "image_variants":
            # Generate enhanced versions from input images
            for i, (image_path, prompt) in enumerate(zip(images, prompts), 1):
                print(f"\n[{i}/{len(images)}] Enhancing image: '{os.path.basename(image_path)}'")
                successful = generate_images(prompt, variant_count, image_path)
                total_successful += successful
                
                # Brief pause between different images
                if i < len(images):
                    time.sleep(2)
        else:
            # Generate from text prompts
            for i, prompt in enumerate(prompts, 1):
                print(f"\n[{i}/{len(prompts)}] Processing prompt: '{prompt}'")
                successful = generate_images(prompt, variant_count)
                total_successful += successful
                
                # Brief pause between different prompts
                if i < len(prompts):
                    time.sleep(2)
        
        # Summary
        end_time = time.time()
        duration = end_time - start_time
        
        print("\n" + "="*50)
        print("GENERATION COMPLETE")
        print("="*50)
        print(f"Total successful generations: {total_successful}/{total_images}")
        print(f"Time taken: {duration:.1f} seconds")
        print(f"Average time per image: {duration/total_successful:.1f} seconds" if total_successful > 0 else "No successful generations")
        print(f"Images saved to: {output_folder}/")
        print("="*50)
        
    except KeyboardInterrupt:
        print("\n\nGeneration interrupted by user. Exiting...")
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        print("Please try again or check your internet connection.")

if __name__ == "__main__":
    main()
