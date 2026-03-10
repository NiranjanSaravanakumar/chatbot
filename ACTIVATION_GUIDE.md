# PDF Study Assistant - Activation Guide

Follow this step-by-step process to activate and run the project locally.

## Step 1: Open Your Terminal
Open a terminal window.
- **Windows**: Use **PowerShell** or **Command Prompt** (search for them in the Start menu).
- **macOS / Linux**: Open the **Terminal** app.

## Step 2: Navigate to the Project Folder
In your terminal, use the `cd` (change directory) command to get to the folder where the project is saved.
```bash
# Example
cd C:\Users\YourName\Documents\chatbot
```

## Step 3: Create a Virtual Environment
A virtual environment keeps the project's dependencies isolated from your main system.
```bash
python -m venv .venv
```
*(This creates a hidden folder named `.venv` inside your project directory.)*

## Step 4: Activate the Virtual Environment
You must activate the environment every time you want to work on or run the project.

- **On Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **On Windows (Command Prompt):**
  ```cmd
  .venv\Scripts\activate.bat
  ```
- **On macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```
*(You will know it worked if you see `(.venv)` appear at the beginning of your terminal prompt.)*

## Step 5: Install Requirements
Now that the environment is active, install the necessary Python packages.
```bash
pip install -r requirements.txt
pip install langchain-text-splitters
```
*(Downloading the packages might take a few minutes depending on your internet connection.)*

## Step 6: Start the Application
Run the Streamlit app.
```bash
streamlit run app.py
```

## Step 7: Open in Browser
The terminal will display a local network URL. Your default web browser should open automatically to:
`http://localhost:8501`

*(If the browser doesn't open automatically, just copy and paste `http://localhost:8501` into your browser's address bar.)*

---

## What Happens Next?
Once the server is running, you can:
- **Upload your PDF files** via the sidebar on the left.
- **Wait** for the system to extract the text and build a searchable index (this may take a moment depending on the file size).
- **Ask questions** in the chat box at the bottom. The AI will respond based entirely on the contents of the PDF you provided!

---

## Summary Points
- **Isolate your environment**: Always use the `.venv` folder to keep dependencies contained so they don't break other projects.
- **Activate first**: You MUST activate the virtual environment (`.venv\Scripts\activate` or similar) *every single time* you open a new terminal window to work on the app.
- **Install once**: You only need to run `pip install -r requirements.txt` once (unless the requirements change).
- **Run the app**: The core command to start the application is simply `streamlit run app.py`. 
- **Model Download**: The very first time you use the app, it will download necessary AI models. Be patient during this initial run!

---

### Quitting the App
When you are completely finished using the application:
1. Go back to your terminal window where the server is running.
2. Press `Ctrl + C` on your keyboard to stop the Streamlit server.
3. Type `deactivate` and press Enter to exit the virtual environment cleanly.
