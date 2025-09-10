from transformers import pipeline
from PIL import Image

# Load a lightweight image captioning model
image_captioner = pipeline("image-to-text", model="Salesforce/blip-image-captioning-large")

def generate_artwork_description(image_path):
    """Generate an engaging artwork description from image. Use vivid language and make it appealing for gallery audiences."""
    
    # Generate image caption
    image = Image.open(image_path)
    caption_result = image_captioner(image)
    image_description = caption_result[0]['generated_text']
    
    # Create the prompt
    prompt = f"""Write a short, engaging description for an artwork based on the following image and artist notes. 
    Use vivid language and make it appealing for gallery audiences. 
    Ensure that the description is SEO-ready, simplifying paperwork and attracting more jurors and buyers. Aim for 200-300 words.

Image description: {image_description}

Description:"""
    
    return prompt

# Simple usage
if __name__ == "__main__":
    # Set your image path here
    image_path = "art/basket.png"
    
    # Generate the prompt
    description_prompt = generate_artwork_description(image_path)
    print(description_prompt)