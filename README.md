# AstroBot - Space & Astronomy Chatbot

A RAG-based chatbot built using LangChain, OpenAI, and ChromaDB that answers questions about space and astronomy using a custom knowledge base.

---

## Domain: Space & Astronomy

The chatbot specializes in space-related topics including:
- The solar system (planets, moons, the Sun)
- Stars and how they form and die (black holes, neutron stars, white dwarfs)
- Galaxies and the universe (Big Bang, dark matter, dark energy)
- Space exploration history (Apollo, ISS, Mars rovers, James Webb Telescope)
- Exoplanets and the search for life beyond Earth
- Comets, asteroids, and dwarf planets

---

## Setup Instructions

### Requirements
- Python 3.9 or above
- An OpenAI API key (get one at https://platform.openai.com)

### Steps

1. Extract the ZIP and go into the folder:
```
cd space_chatbot
```

2. (Optional but recommended) Create a virtual environment:
```
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

3. Install dependencies:
```
pip install -r requirements.txt
```

4. Set your OpenAI API key as an environment variable (never hardcode it):
```bash
# Windows
set OPENAI_API_KEY=sk-your-key

# Mac/Linux
export OPENAI_API_KEY=sk-your-key
```
You can also copy `.env.example` to `.env` and put your key there.

5. Run the chatbot:
```
python app.py
```

The first time you run it, it will load the knowledge base, generate embeddings, and save them to a local `chroma_db/` folder. After that it reuses the saved database so it starts up faster.

---

## Example Questions and Answers

**Q1: How are black holes formed?**

AstroBot: Black holes form when a very massive star runs out of fuel and collapses under its own gravity in a supernova explosion. What's left behind is an object so dense that not even light can escape its gravitational pull. The boundary around a black hole is called the event horizon. At its center is a singularity — a point of infinite density. The first ever image of a black hole was taken in 2019 by the Event Horizon Telescope, showing the supermassive black hole M87* about 55 million light-years away. Stephen Hawking also theorized that black holes slowly lose energy over time through what's called Hawking Radiation.

---

**Q2: Which moons in our solar system might have life on them?**

AstroBot: The two strongest candidates are Europa (a moon of Jupiter) and Enceladus (a moon of Saturn). Europa has a vast ocean of liquid water beneath its thick icy surface, kept warm by tidal forces from Jupiter's gravity. Enceladus actually shoots geysers of water vapor out from its south pole, which tells us there's a liquid ocean underneath with hydrothermal activity — similar to the deep-sea vents on Earth where life thrives without sunlight. Titan (Saturn) is also interesting because it has lakes of liquid methane, though any life there would be completely different from anything we know.

---

**Q3: What is the difference between dark matter and dark energy?**

AstroBot: They are two separate mysteries. Dark matter is invisible matter that we cannot see or detect directly, but we know it is there because of how it affects the gravity of galaxies — without it, galaxies would spin apart. It makes up about 27% of everything in the universe. Dark energy, on the other hand, is a force that is causing the universe to expand at an accelerating rate. It was discovered in 1998 when scientists noticed distant supernovae were moving away from us faster than expected. Dark energy makes up roughly 68% of the universe. The stuff we can actually see — stars, planets, gas — is only about 5% of the total.

---

## Project Structure

```
space_chatbot/
├── app.py                      # main script with full RAG pipeline
├── requirements.txt            # list of required libraries
├── README.md                   # this file
└── data/
    └── space_knowledge.txt     # the knowledge base document
```

## Notes
- The `chroma_db/` folder gets created automatically on the first run.
- You can add more `.txt` or `.pdf` files to the `data/` folder to expand what the bot knows. Just delete `chroma_db/` and re-run to rebuild the index.
