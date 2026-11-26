# IT Help Desk Knowledge Base

A Module 04 **Chat With Your Documents** project. It answers questions using sample or uploaded documents and displays the passages cited by the answer.

## How it works

1. Read the built-in guides or extract text from uploaded PDF, Markdown, or text files.
2. Split documents into 120-word windows with 24 words of overlap. Track each source name and each PDF page.
3. Generate 768-dimensional document embeddings with Gemini and store them in a SQLite database with the sqlite-vec extension.
4. Embed the question with the query task type and find the four nearest passages by cosine similarity. A similarity floor of 0.40 filters weak matches.
5. Give Gemini the qualifying passages and request an answer with source IDs. The app checks that every returned ID belongs to a retrieved passage and shows the excerpts for review. It declines answers with no usable sources. Source validation verifies the IDs. Checking the excerpts verifies the substance.

The app keeps the current index and up to eight exchanges in the browser session on the server. Each question is retrieved independently. Rebuilding the index replaces the current document set and clears the chat. The retrieval cutoff is a demo setting and may need tuning for other collections.

## Run locally

Use Python 3.12 with an SQLite build that permits loadable extensions. Install the dependencies and start Streamlit.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Set `GEMINI_API_KEY` in the environment before launch or add it to a local `.streamlit/secrets.toml` file.

```toml
GEMINI_API_KEY = "YOUR_KEY_HERE"
```

Keep the secrets file and API key out of the public repository. Text sent for embedding or generation goes to the Gemini API. The upload mode is intended for public or sample documents. It accepts three files of up to 1 MB each, up to 15 pages per text PDF and up to 48 indexed passages total.

## Test the app

Select **Sample IT guides**, click **Build index**, and try these questions.

| Question | Expected behavior |
|---|---|
| Several coworkers lost wireless access. What details should I gather first? | Uses the Office Wi-Fi troubleshooting guide and cites the passage about scope. |
| The payroll portal fails on several devices but other apps work. Which team handles it? | Names payroll application support and shows its source passage. |
| What is the company’s parental leave policy? | Says the indexed guides do not contain the answer. |

To test upload mode, upload a short text file with a fictional fact that is unique to the file. Build a fresh index, ask about that fact, and check that its filename is shown under **Source passages**.

## Try on Streamlit Community Cloud

Choose your GitHub repository and the `main` branch, set the main file path to `app.py`, and select Python 3.12 if available. Set `GEMINI_API_KEY` under **Advanced settings → Secrets**. Reuse the key already configured for your Module 03 app if it has access to the required models. Keep the repository public for the internship submission.

The Module 04 dashboard lists a GitHub repository and a LinkedIn post. Run the checks above before describing the results in your post.
