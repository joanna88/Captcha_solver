#!/usr/bin/env python3

"""
This script generates a dataset of CAPTCHA images. Each image contains a random string of characters, 
and the corresponding label is the string itself. The generated images are saved in a specified directory.

The script uses the `captcha` library to create CAPTCHA images. You can install it using pip:
    pip install captcha

The main functions in this script are:
- `get_captcha_string(i)`: Generates a random string of uppercase letters and digits of length `i`.
- `get_captcha_image(input_string, output_path)`: Creates a CAPTCHA image from the given input string 
                                                    and saves it to the specified output path.


"""

import os
import random
import string
import argparse

from captcha.image import ImageCaptcha


def get_captcha_string(i):
    """ 
    Generates a random string of uppercase letters and digits of length `i`.

    :param i: int
        length of the generated string
    :return: str
        generated random string
    
    """

    char_set = string.ascii_uppercase + string.digits
    captcha_string = ''.join(random.sample(char_set*i, i))

    return captcha_string


def get_captcha_image(input_string, output_path):
    """ 
    Creates a CAPTCHA image from the given input string and saves it to the specified output path.

    :param input_string: str
        the string to be included in the CAPTCHA image
    :param output_path: str
        the file path where the generated CAPTCHA image will be saved
    
    
    """

    image = ImageCaptcha(width = 100, height = 50) 
    data = image.generate(input_string) 
 
    image.write(input_string, output_path)

def args_parser():
    """ 
    Parses command-line arguments for the script.

    :return: argparse.Namespace
        the parsed command-line arguments
    
    """

    parser = argparse.ArgumentParser(description="Generate a dataset of CAPTCHA images.")
    parser.add_argument("--output_dir", type=str, default="captcha_images", help="Directory to save generated CAPTCHA images.")
    parser.add_argument("--num_images", type=int, default=10000, help="Number of CAPTCHA images to generate.")
    
    return parser.parse_args()

def main():

    args = args_parser()
    output_dir = args.output_dir
    num_images = args.num_images
    

    for i in range(num_images):
        captcha_string = get_captcha_string(5)  
        output_path = os.path.join(output_dir, f"{captcha_string}.png")  
        get_captcha_image(captcha_string, output_path)  


if __name__ == "__main__":
    main()