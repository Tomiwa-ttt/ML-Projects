# %% [markdown]
# # Create an Audiobook from a PDF
# ## This task tests your ability to apply Text to Speech conversion and Extraction of Text from PDF files in the creation of an audiobook from a PDF file

# %% [markdown]
# ### Steps
# - Extract text from PDF file
# - Clean the text
# - Convert the text into speech
# - Save the speech
# - Play the speech

# %% [markdown]
# ---
# ## 1. Extract Text from PDF
# - Use **PyPDF2**

# %% [markdown]
# ### Install the library

# %%
#!pip install PyPDF2

# %% [markdown]
# ### Import the library

# %%
import PyPDF2
import os
import re

print(f"PyPDF2 version: {PyPDF2.__version__}")

# %% [markdown]
# ### Extract the text

# %%
PDF_PATH = "ML EXAM.pdf"   
extracted_pages = []

with open(PDF_PATH, "rb") as pdf_file:
    reader = PyPDF2.PdfReader(pdf_file)
    total_pages = len(reader.pages)
    print(f"Total pages in PDF: {total_pages}")

    for page_num, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text()
        if page_text:
            extracted_pages.append(page_text)
            print(f"  ✔ Page {page_num}/{total_pages} extracted")
        else:
            print(f"  ⚠ Page {page_num}/{total_pages} — no extractable text (image-only page?)")


raw_text = "\n".join(extracted_pages)
print(f"\nTotal characters extracted: {len(raw_text)}")

# %% [markdown]
# ### Print the extracted text

# %%
# Preview the first 1000 characters of the extracted text
print("EXTRACTED TEXT PREVIEW")
print(raw_text[:])

# %% [markdown]
# 
# ## 1b. Clean the Extracted Text
# 

# %%
def clean_text(text: str) -> str:
    """
    Clean raw PDF-extracted text for better TTS quality.
    - Collapses multiple newlines/carriage-returns into a single space
    - Removes excessive whitespace
    - Strips leading/trailing spaces
    """
    # Replace newlines and carriage returns with a space
    text = re.sub(r"[\r\n]+", " ", text)
    # Collapse multiple spaces into one
    text = re.sub(r" +", " ", text)
    # Strip ends
    text = text.strip()
    return text

cleaned_text = clean_text(raw_text)

print("Characters before cleaning : {len(raw_text)}")
print("Characters after  cleaning : {len(cleaned_text)}")
print("Cleaned Text Preview (first 500 chars)")
print(cleaned_text[:500])

# %% [markdown]
# ---
# ## 2. Convert the Text into Speech
# - Use **pyttsx3**

# %% [markdown]
# ### Install the library

# %%
#!pip install pyttsx3

# %% [markdown]
# ### Import the library

# %%
import pyttsx3

print("pyttsx3 imported successfully")

# %% [markdown]
# ### Initialize a Speaker object

# %%
# Initialize the TTS engine
engine = pyttsx3.init()

# Configure speech properties
engine.setProperty("rate", 150)      # Speech speed: words per minute (default ~200)
engine.setProperty("volume", 1.0)    # Volume: 0.0 (mute) to 1.0 (max)

# List available voices
voices = engine.getProperty("voices")
print(f"Available voices ({len(voices)}):")
for i, voice in enumerate(voices):
    print(f"  [{i}] {voice.name}  |  id: {voice.id}")

# Select the first voice (index 0 = typically male; index 1 = typically female)
engine.setProperty("voice", voices[2].id)
print(f"\nSelected voice: {voices[2].name}")

# %% [markdown]
# ### Convert the text

# %%
# Queue the cleaned text for speech synthesis
engine.say(cleaned_text)

print("Text queued for speech synthesis.")
print(f"Total characters to speak: {len(cleaned_text)}")

# %% [markdown]
# ### Save the audio

# %%
# Output file path
OUTPUT_WAV = "audiobook.wav"

# Save TTS output directly to a WAV file
engine.save_to_file(cleaned_text, OUTPUT_WAV)

# Block until the engine has finished processing
engine.runAndWait()

print(f"Audio saved to: {os.path.abspath(OUTPUT_WAV)}")

# %% [markdown]
# ### Verify the saved file

# %%
if os.path.exists(OUTPUT_WAV):
    file_size_kb = os.path.getsize(OUTPUT_WAV) / 1024
    print(f"✔ File exists: {OUTPUT_WAV}")
    print(f"  Size: {file_size_kb:.2f} KB")
else:
    print("✘ File was NOT created. Check the engine configuration.")

# %% [markdown]
# ---
# ## 3. Play the Speech
# Plays the saved WAV file using the platform's default audio player.

# %%
import platform

system = platform.system()
print(f"Detected OS: {system}")

if system == "Windows":
    os.system(f'start "" "{OUTPUT_WAV}"')
elif system == "Darwin":          # macOS
    os.system(f'afplay "{OUTPUT_WAV}"')
elif system == "Linux":
    os.system(f'aplay "{OUTPUT_WAV}"')
else:
    print("Auto-play not supported on this platform. Please open the WAV file manually.")

print("\n Audiobook creation complete!")


