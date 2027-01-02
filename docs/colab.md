# Try the tutorials in Google Colab

Colab runs Python in your browser, on one of Google's computers. There's nothing to install, and you can use a graphics card for free, so it's a quick way to
try things out. All you need is a Google account.

## Open one

| | |
|---|---|
| [Getting started](getting-started.md) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tenslib/tensrun-python/blob/main/docs/colab/getting-started.ipynb) |
| [See how a model works](how-models-work.md) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tenslib/tensrun-python/blob/main/docs/colab/how-models-work.ipynb) |
| [Ask questions about your own documents](ask-your-documents.md) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tenslib/tensrun-python/blob/main/docs/colab/ask-your-documents.ipynb) |
| [Turn messages into a spreadsheet](text-to-spreadsheet.md) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tenslib/tensrun-python/blob/main/docs/colab/text-to-spreadsheet.ipynb) |
| [Let a model use your functions](tools.md) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tenslib/tensrun-python/blob/main/docs/colab/tools.ipynb) |
| [Use tools that other people wrote](mcp.md) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tenslib/tensrun-python/blob/main/docs/colab/mcp.ipynb) |
| [Work with pictures](pictures.md) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tenslib/tensrun-python/blob/main/docs/colab/pictures.ipynb) |
| [Make it faster, or fit a bigger model](faster.md) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tenslib/tensrun-python/blob/main/docs/colab/faster.ipynb) |
| [Going further with tenslib](going-further.md) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tenslib/tensrun-python/blob/main/docs/colab/going-further.ipynb) |

If you're new to all this, start with the second. It's the one for finding out what these models are.
## Run it

A notebook is text with pieces of code in it. Click on a piece of code and press Shift+Enter to run it, and what it prints appears underneath. Go from the top
down, because each piece needs the ones before it. **Runtime > Run all** does the lot.

Colab warns you that the notebook is from GitHub and not from Google. That's normal, and you can read all the code before you run it.

The first piece that uses a model takes longest, because the model has to be downloaded. These notebooks use small ones, of about 3 GB. Larger ones work the same
way, but you may be waiting for a while.

## Keep it

Changes you make are gone when you close the tab, unless you choose **File > Save a copy in Drive**. Then you have a notebook of your own, and you'll find it in
your Google Drive in a folder called Colab Notebooks.

## The graphics card

The notebooks ask for one by themselves. To see which you have, or to change it, go to **Runtime > Change runtime type**. The free one is usually a T4, and the
model in the first notebook writes about 80 tokens a second on it, which is far quicker than you can read.

How much you can use for free changes from day to day, and Google doesn't say. If there's no card to be had, the notebooks still work, only much more slowly.

## Your own files

Click on the folder at the left to see the files of this session. You can drag your own into it, and download what you've made: click on the three dots beside a
file. Or upload from a piece of code:

```text
from google.colab import files

files.upload()                      # asks you for files
files.download("messages.csv")      # gives you one back
```

To use files that are in your Google Drive, and to save things there:

```text
from google.colab import drive

drive.mount("/content/drive")       # asks for permission first
folder = "/content/drive/MyDrive/Notes"
```

## Good to know

- **Everything but the notebook is temporary.** When you've been away for a while, or after some hours, the session ends, and its files and models are gone.
  Download what you want to keep, or save it to your Drive. Next time, run the notebook from the top.
- **It isn't private in the way your own computer is.** The model runs on Google's computer, so your text and files go there. For anything you wouldn't put
  online, [install it at home](getting-started.md).
- **There's no notebook for [the server](serve.md).** Google often stops free sessions that are used through a web page of their own.

Google's [own questions and answers](https://research.google.com/colaboratory/faq.html) have the details.

When you want to go on without the notebook, each tutorial ends with a whole program to copy to your own computer.
