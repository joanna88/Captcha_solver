#!/usr/bin/env python3

"""
This script analyzes a dataset of CAPTCHA images and generates visualizations to understand 
the distribution of characters in the dataset. It reads the CAPTCHA images from a specified 
directory, extracts relevant information such as the label and characters, and creates plots 
to visualize the character distribution and example images.

The main functions in this script are:
- `get_data(input_file)`: Extracts information from the filename of a CAPTCHA image, including the path, 
                            filename, extension, label, label size, and individual characters.
- `plot_char_distribution(df, output_file)`: Creates a bar plot showing the distribution of characters 
                                                in the dataset.
- `plot_example_images(sample, output_file)`: Displays a sample of CAPTCHA images along with 
                                            their filenames and shapes.
- `args_parser()`: Parses command-line arguments for the script, allowing users to specify input and output 
                                                            directories.


"""

import os
import glob
import argparse

import pandas as pd

import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

plt.style.use('classic')
sns.set_style('whitegrid')
sns.set_palette('Set2')


def get_data(input_file):
    """
    Extracts information from the filename of a CAPTCHA image, including the path, filename, extension, label,
    label size, and individual characters.

    :param input_file: str
        the file path of the CAPTCHA image
    :return: list
        a list containing the extracted information: [path, filename, extension, label, label size, 
        char1, char2, char3, char4, char5]
    """

    path = os.path.abspath(input_file)
    filename = os.path.basename(input_file)
    ext = filename.split('.')[1]
    label = filename.split('.')[0]
    labelsize = len(input_file.split('.')[0])
    char1 = label[0]
    char2 = label[1]
    char3 = label[2]
    char4 = label[3]
    char5 = label[4]

    return [path, filename, ext, label, labelsize, char1, char2, char3, char4, char5]


def plot_char_distribution(df, output_file):
    """
    Creates a bar plot showing the distribution of characters in the dataset.

    :param df: pandas.DataFrame
        a DataFrame containing the extracted information from the CAPTCHA images
    :param output_file: str
        the file path where the generated plot will be saved
    """

    char_count = pd.DataFrame(df['char1'].value_counts()
                              + df['char2'].value_counts()
                              + df['char3'].value_counts()
                              + df['char4'].value_counts()
                              + df['char5'].value_counts()
                              ).reset_index()  

    char_count.columns = ['Character', 'Count']

    sns.barplot(data=char_count, x='Character', y='Count')
    plt.savefig(output_file)


def plot_example_images(sample, output_file):
    """
    Displays a sample of CAPTCHA images along with their filenames and shapes.

    :param sample: list
        a list of file paths for the sample CAPTCHA images to be displayed
    :param output_file: str
        the file path where the generated plot will be saved
    """

    fig = plt.figure(figsize=(20, 5))  
    pos = 1

    for filename in sample:

        img = mpimg.imread(filename)
        fig.add_subplot(2, 3, pos) 
        pos = pos + 1
        plt.imshow(img)
        plt.title('filename=' + filename + ' shape=' + str(img.shape))

    plt.savefig(output_file)


def args_parser():
    """ 
    Parses command-line arguments for the script.

    :return: argparse.Namespace
        the parsed command-line arguments
    
    """

    parser = argparse.ArgumentParser(description="Analyze the CAPTCHA dataset and generate visualizations.")
    parser.add_argument("--input_dir", type=str, default="data/raw/", help="Directory containing the raw CAPTCHA images.")
    parser.add_argument("--output_dir", type=str, default="plots/", help="Directory to save generated plots.")
    
    return parser.parse_args()


def main():

    args = args_parser()

    input_dir = args.input_dir
    output_dir = args.output_dir

    files = glob.glob(input_dir + "*.png")

    df = pd.DataFrame(columns=['path', 'filename','extension','label','labelsize',
                              'char1','char2','char3','char4','char5'])

    for f in files:
        df.loc[len(df)] = get_data(f)

    plot_char_distribution(df, output_dir + "char_distribution.png")
    plot_example_images(files[:6], output_dir + "example_images.png")
    
    df.to_csv(output_dir + "analyzed_dataset.csv", index=False)


if __name__ == "__main__":
    main()
