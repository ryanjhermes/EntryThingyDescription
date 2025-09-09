from transformers import pipeline
from PIL import Image

# Load a lightweight image captioning model
image_captioner = pipeline("image-to-text", model="Salesforce/blip-image-captioning-large")

def generate_artwork_description(image_path, artist_notes=""):
    """Generate an engaging artwork description from image. Use vivid language and make it appealing for gallery audiences."""
    
    # Generate image caption
    image = Image.open(image_path)
    caption_result = image_captioner(image)
    image_description = caption_result[0]['generated_text']
    
    # Create the prompt
    prompt = f"""Write a short, engaging description for an artwork based on the following image and artist notes. Use vivid language and make it appealing for gallery audiences. 

Image description: {image_description}

Description:"""
    
    return prompt

# Simple usage
if __name__ == "__main__":
    # Set your image path here
    image_path = "art/sculpture.png"
    
    # Generate the prompt
    description_prompt = generate_artwork_description(image_path, artist_notes)
    print(description_prompt)