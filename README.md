# curio-museum-guide

Curio: a RAG-based AI museum guide using NFC tags and the Metropolitan Museum of Art Open Access (CC0) collection.

Visitors tap an NFC plaque beside an exhibit, authenticate once, choose their preferred guide style (length, tone, and language), and converse with an AI museum guide grounded strictly in the museum's records.

## Project Structure

```text
curio-museum-guide/
├── backend/
│   ├── __init__.py
│   ├── auth.py        # Password hashing (bcrypt) & JWT token helpers
│   ├── config.py      # Environment & RAG configuration
│   ├── db.py          # SQLite schema and user/preferences queries
│   ├── main.py        # FastAPI app, API routes, /tap/{exhibit_id}, static pages
│   └── rag.py         # ChromaDB retrieval, similarity threshold, Gemini prompting
├── frontend/
│   ├── index.html     # Auth page (Log In / Sign Up)
│   ├── preferences.html
│   ├── home.html      # NFC prompt + Demo mode simulator dropdown
│   ├── chat.html      # Exhibit placard + AI conversation
│   └── static/
│       ├── app.js
│       └── styles.css
├── data/
│   ├── artifacts.json # Seeded Met Open Access artifact records
│   ├── curio.db       # SQLite database (created on first run)
│   └── chroma_db/     # Persistent ChromaDB vector store (created by seed_data.py)
├── seed_data.py       # Fetches Met CC0 artifacts, chunks, embeds, loads ChromaDB
├── requirements.txt
└── .env.example
```

## Setup Instructions

1. **Create a virtual environment and install dependencies**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables**

   Copy `.env.example` to `.env` and add your Gemini API key (and a strong `JWT_SECRET`):

   ```bash
   cp .env.example .env
   ```

   Edit `.env`:

   ```ini
   GEMINI_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini-3.5-flash-lite
   JWT_SECRET=replace_with_a_long_random_secret
   ```

3. **Seed the museum dataset and ChromaDB vector store**

   ```bash
   python seed_data.py
   ```

   This fetches Ancient Egyptian artifacts with primary images and descriptions from the Met Museum Open Access API (`https://collectionapi.metmuseum.org`), saves them to `data/artifacts.json`, splits each record into overlapping chunks, embeds them (`all-MiniLM-L6-v2` via ChromaDB), and stores them in `data/chroma_db`. If the Met API is unreachable, it automatically falls back to a curated local `data/artifacts.json` dataset.

4. **Start the FastAPI server**

   ```bash
   uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
   ```

   Open `http://localhost:8000` in your browser. On a desktop/laptop without NFC, sign up, set your preferences, and use the **Demo mode: simulate tap** dropdown on the Home page to jump into any exhibit's chat.

## Writing NFC Tags

Each physical exhibit plaque stores a single NDEF **URL** record pointing to your deployed host:

```text
https://<host>/tap/<exhibit_id>
```

For example: `https://curio.example.com/tap/544442` (or `http://<your-local-ip>:8000/tap/544442` when testing on local Wi-Fi).

### Writing tags with the free "NFC Tools" app
1. Install **NFC Tools** (available free on iOS and Android).
2. Open **Write** -> **Add a record** -> **URL / URI**.
3. Enter `https://<host>/tap/<exhibit_id>` (matching an `id` from `data/artifacts.json`).
4. Tap **Write** and hold the back of your phone against a blank NTAG213 / NTAG215 / NTAG216 sticker.

### Phone scanning behavior
- **Android**: Modern Android phones read NDEF URL tags natively from the lock/home screen with no extra app required and open the URL directly in the browser.
- **iPhone (iOS)**: Background tag reading (available on iPhone XS / XR and newer) detects the NDEF URL automatically when the screen is awake and displays a notification banner that opens the tag URL in Safari.

When `/tap/<exhibit_id>` is opened, Curio checks if the visitor is signed in (redirecting to the login page and back if needed) and then opens the Chat page for that artifact.
