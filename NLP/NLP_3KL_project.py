# say hi to Eng: omar 3kl (3.321) 
# by omar ahmed akl (231031) for DR mohammed kazim 
# section (4) Eng El-zharaa tawfek
import tkinter as tk
from tkinter import ttk
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import nltk
from nltk.corpus import stopwords
import string

# Download stopwords
nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

# Clean text
def clean_text(text):
    text = text.lower()
    text = "".join([c for c in text if c not in string.punctuation])
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)


# ---------------------- BIG EMOTION DATASET -------------------------
data = {
    "text": [
        # HAPPY (20)
        "I feel so happy today",
        "This really made my day",
        "I'm smiling nonstop",
        "I love how this turned out",
        "I'm in such a good mood",
        "Everything feels wonderful",
        "What a beautiful moment",
        "I can't stop feeling joyful",
        "Today is full of positivity",
        "This makes my heart warm",
        "I'm genuinely cheerful right now",
        "I feel light and free",
        "Life feels amazing at the moment",
        "I'm filled with happiness",
        "This brought me pure joy",
        "I feel blessed today",
        "My mood is incredibly good",
        "I'm so delighted",
        "Everything feels right today",
        "This happiness is unreal",

        # EXCITED (20)
        "I'm so excited right now",
        "This is thrilling",
        "I can't wait for what's next",
        "I'm full of energy",
        "My heart is racing with excitement",
        "This moment feels electric",
        "I'm pumped for this",
        "I feel super hyped",
        "I'm looking forward to this so much",
        "This got me fired up",
        "I can't sit still",
        "This is unbelievably exciting",
        "I'm bursting with excitement",
        "I'm eager to see what happens",
        "This is so fun",
        "I'm thrilled",
        "My excitement is through the roof",
        "I feel adventurous",
        "I love this adrenaline rush",
        "I'm jumping with excitement",

        # PROUD (20)
        "I'm proud of myself",
        "This achievement means a lot",
        "I did a great job",
        "I feel accomplished",
        "I'm proud of how far I've come",
        "My effort really paid off",
        "This made me feel confident",
        "I impressed myself today",
        "I'm proud of my progress",
        "This success feels amazing",
        "I proved I can do it",
        "I didn’t think I would make it, but I did",
        "This moment makes me proud",
        "I achieved something meaningful",
        "I'm proud of this result",
        "This is a personal victory",
        "My hard work shines",
        "I earned this moment",
        "I'm proud of my abilities",
        "I feel like a winner",

        # ANGRY (20)
        "I'm furious right now",
        "This really pissed me off",
        "I can't believe this nonsense",
        "I'm extremely angry",
        "This made my blood boil",
        "I'm irritated beyond limits",
        "I want to scream",
        "This situation is infuriating",
        "I'm mad at everything right now",
        "I feel rage inside me",
        "I'm losing my patience",
        "This is driving me crazy",
        "I can't stand this anymore",
        "I'm so triggered",
        "This made me explode",
        "I'm offended and angry",
        "My anger is uncontrollable",
        "This got on my nerves",
        "This is completely unacceptable",
        "I'm boiling with anger",

        # FRUSTRATED (20)
        "I'm really frustrated",
        "This is so exhausting",
        "I can't figure this out",
        "Why is this so difficult",
        "I'm stuck and annoyed",
        "This isn't working",
        "I feel mentally drained",
        "Nothing is going right",
        "I'm tired of trying",
        "This situation is stressful",
        "I'm losing hope",
        "This keeps bothering me",
        "I'm overwhelmed",
        "I feel helpless",
        "Why can't this be easier",
        "I feel completely jammed",
        "I'm irritated by this",
        "Everything feels blocked",
        "This is getting on my mind",
        "I'm fed up with this",

        # ANNOYED (20)
        "I'm annoyed",
        "This is irritating",
        "Stop bothering me",
        "I'm tired of this noise",
        "This keeps annoying me",
        "Why is this happening again",
        "I'm mildly frustrated",
        "I'm not in the mood",
        "This is so unnecessary",
        "I'm done with this",
        "This is bothering me",
        "It's getting ridiculous",
        "I'm slightly angry",
        "This is such an inconvenience",
        "That comment annoyed me",
        "I feel bugged",
        "This is frustrating me",
        "I don't want to deal with this",
        "I'm getting irritated",
        "This situation is annoying",

        # SAD (20)
        "I feel sad today",
        "My heart feels heavy",
        "I'm feeling down",
        "I want to cry",
        "Today hurts",
        "I feel broken",
        "I'm not okay",
        "This day feels empty",
        "I miss how things used to be",
        "I feel hopeless",
        "I can't stop thinking negatively",
        "Everything feels dull",
        "I feel lonely",
        "I feel miserable",
        "I’m emotionally tired",
        "I just want to be alone",
        "Today feels depressing",
        "My mood is really low",
        "I feel hurt",
        "I feel lost",

        # SCARED (20)
        "I'm scared",
        "This situation is frightening",
        "I feel unsafe",
        "My heart is trembling",
        "I'm terrified",
        "I feel danger around me",
        "I'm shaking",
        "I don't feel secure",
        "Something feels wrong",
        "I want to run away",
        "I'm panicking",
        "This makes me fear for my life",
        "I'm scared to move",
        "I feel haunted",
        "My fear is taking over",
        "I'm extremely tense",
        "I'm frightened",
        "This is overwhelming me",
        "I'm afraid something will happen",
        "I feel threatened",

        # ANXIOUS (20)
        "I feel anxious",
        "My mind won't stop racing",
        "I'm overwhelmed with thoughts",
        "I can't calm down",
        "I feel nervous",
        "My chest feels tight",
        "I keep overthinking",
        "This situation stresses me",
        "I'm worried about everything",
        "I can't relax",
        "I feel tense",
        "My anxiety is high",
        "I feel uneasy",
        "I can't focus",
        "I'm scared of the unknown",
        "I feel pressured",
        "I'm afraid things will go wrong",
        "I feel mentally unstable",
        "I feel insecure",
        "My anxiety is killing me",

        # SHY (20)
        "I'm shy around people",
        "I don't know what to say",
        "I feel too quiet",
        "Social situations make me nervous",
        "I avoid eye contact",
        "I'm not good at talking",
        "I'm too shy to speak",
        "I feel awkward in groups",
        "I'm soft-spoken",
        "I feel small around others",
        "I prefer staying silent",
        "I get nervous easily",
        "I'm shy in conversations",
        "I blush quickly",
        "I freeze when people look at me",
        "I'm embarrassed to speak",
        "I keep my words short",
        "I hide my feelings",
        "I avoid attention",
        "I feel timid",

        # EMBARRASSED (20)
        "I'm embarrassed",
        "That moment was humiliating",
        "I wish I could disappear",
        "I feel ashamed",
        "This is so awkward",
        "My face is turning red",
        "I can't believe that happened",
        "That was embarrassing",
        "I feel stupid",
        "I don't want to talk about it",
        "I feel exposed",
        "I feel cringe",
        "That made me uncomfortable",
        "I feel guilty and embarrassed",
        "I want to hide",
        "That was a disaster",
        "I'm embarrassed thinking about it",
        "Everyone saw me",
        "I feel absolutely awkward",
        "I feel like sinking into the ground",

        # AWKWARD (20)
        "This is awkward",
        "I don't know how to act",
        "The silence is weird",
        "I feel uncomfortable",
        "This moment is strange",
        "I feel tense",
        "This interaction is odd",
        "I feel out of place",
        "That was an awkward smile",
        "I don't know what to say",
        "I'm unsure of how to move",
        "This situation is weird",
        "My timing was bad",
        "This feels messy",
        "I feel confused",
        "I feel socially weird",
        "That comment was off",
        "I feel clumsy",
        "That was an awkward pause",
        "This is socially uncomfortable",

        # ASHAMED (20)
        "I'm ashamed",
        "I regret what I did",
        "I feel guilty",
        "I can't forgive myself",
        "I feel unworthy",
        "I feel horrible",
        "I'm disappointed in myself",
        "I feel like a failure",
        "I wish I could undo things",
        "I messed up",
        "I feel morally wrong",
        "I hate myself right now",
        "I'm ashamed of my actions",
        "I feel disgusted with myself",
        "I let everyone down",
        "I feel exposed",
        "I'm embarrassed and ashamed",
        "I don't deserve kindness",
        "I feel low and guilty",
        "I failed badly",

        # SURPRISED (20)
        "I'm surprised",
        "I didn't expect that",
        "This shocked me",
        "That was unexpected",
        "Wow, unbelievable",
        "I can't believe it",
        "I'm stunned",
        "This caught me off guard",
        "I'm speechless",
        "That surprised me",
        "I'm amazed",
        "This is surprising news",
        "I didn't see that coming",
        "That was sudden",
        "What a revelation",
        "I'm blown away",
        "I'm in total shock",
        "This is unexpected",
        "That surprised me completely",
        "I didn't imagine this happening",

        # NEUTRAL (20)
        "I feel normal",
        "Nothing special today",
        "I feel neutral",
        "This doesn't affect me",
        "I'm neither happy nor sad",
        "I feel okay",
        "Nothing unusual",
        "I'm fine with it",
        "No strong emotions",
        "I'm indifferent",
        "This is average",
        "I feel the same",
        "Nothing changed",
        "I don't really care",
        "This is just another day",
        "I feel stable",
        "My mood is balanced",
        "I'm not feeling much",
        "Everything feels regular",
        "It's a calm and normal day",
    ],

    "label": [
        *["happy"] * 20,
        *["excited"] * 20,
        *["proud"] * 20,
        *["angry"] * 20,
        *["frustrated"] * 20,
        *["annoyed"] * 20,
        *["sad"] * 20,
        *["scared"] * 20,
        *["anxious"] * 20,
        *["shy"] * 20,
        *["embarrassed"] * 20,
        *["awkward"] * 20,
        *["ashamed"] * 20,
        *["surprised"] * 20,
        *["neutral"] * 20
    ]
}


# ---------------------------------------------------------------------

df = pd.DataFrame(data)
df["clean"] = df["text"].apply(clean_text)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["clean"])
y = df["label"]

model = LogisticRegression(max_iter=3000)
model.fit(X, y)


# ---------------- GUI ---------------------

root = tk.Tk()
root.title("3KL Ultimate Emotion Detector (AI NLP)")
root.geometry("700x480")
root.configure(bg="#1a1a2e")

# GRADIENT BACKGROUND CANVAS
canvas = tk.Canvas(root, width=900, height=600, highlightthickness=0)
canvas.place(x=0, y=0)

# gradient colors
for i in range(0, 700):
    color = f"#{1+i//6:02x}{20:02x}{80+i//4:02x}"
    canvas.create_line(0, i, 900, i, fill=color)

# Title
title = tk.Label(
    root,
    text="3KL Ultimate AI Emotion Detector (3.321)",
    font=("Segoe UI Semibold", 22),
    bg= "#1a1a2e",
    fg="white"
)
title.pack(pady=20)

# Input Box Frame
input_frame = tk.Frame(root, bg="#1a1a2e")
input_frame.pack(pady=10)

entry = tk.Entry(
    input_frame,
    width=45,
    font=("Segoe UI", 14),
    bd=0,
    relief="flat",
)
entry.grid(row=0, column=0, ipady=10, pady=10)

# Rounded Button Style with Hover
def on_enter(e):
    analyze_btn["background"] = "#ff6ee7"

def on_leave(e):
    analyze_btn["background"] = "#d865ff"


# Result Box
result_label = tk.Label(
    root,
    text="Emotion: ---",
    font=("Segoe UI Semibold", 20),
    bg="#1a1a2e",
    fg="#ffccff",
    width=25,
    pady=15
)
result_label.pack(pady=20)

# Prediction Function
def analyze():
    text = entry.get().strip()
    if text == "":
        result_label.config(text="Emotion: Please enter text")
        return

    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]

    result_label.config(text=f"Emotion: {prediction.upper()}")


# Analyze Button
analyze_btn = tk.Button(
    root,
    text="Analyze Emotion",
    font=("Segoe UI", 13, "bold"),
    bg="#d865ff",
    fg="white",
    activeforeground="white",
    bd=0,
    padx=20,
    pady=10,
    command=analyze
)
analyze_btn.pack(pady=10)

analyze_btn.bind("<Enter>", on_enter)
analyze_btn.bind("<Leave>", on_leave)

root.mainloop()
