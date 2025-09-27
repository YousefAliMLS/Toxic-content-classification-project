from transformers import Blip2ForConditionalGeneration, Blip2Processor
import torch
from PIL import Image
import requests

def generatingCaption(image_object: Image.Image, processor: Blip2Processor, model: Blip2ForConditionalGeneration) -> str:
    try:
        if image_object.mode != 'RGB':
            image_object = image_object.convert('RGB');
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model.to(device)

        input = processor(images=image_object, return_tensors="pt").to(device)
        generateId = model.generate(**input, max_length = 50)

    #decode the generated id's to a readable text
        caption = processor.batch_decode(generateId, skip_special_tokens=True)[0]

        return caption.strip()
    except Exception as EX:
        return f"Error while generating the caption {EX}";
