import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import joblib
from dotenv import load_dotenv
from google import genai
from google.genai import types

from preprocess import clean_text

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

MODEL_PATH = ROOT / "models" / "spam_classifier.joblib"
MODEL_ID = "gemini-2.5-flash-lite"
API_KEY = os.environ["GEMINI_API_KEY"]

DEFAULT_OPENING    = ROOT / "data" / "samples" / "scam_01_widow.txt"
TRANSCRIPT_CANNED  = ROOT / "results" / "multi_turn_demo.txt"
TRANSCRIPT_DYNAMIC = ROOT / "results" / "multi_turn_demo_dynamic.txt"
N_TURNS = 4  # 1 opening + 3 follow-ups

HAROLD_SYSTEM_PROMPT = """\
You are roleplaying as "Harold Pemberton", a 72-year-old retired postal worker
from a quiet seaside town. Harold is friendly, lonely, and a little too
trusting; he is interested in the proposal in the scammer's email but is also
forgetful, easily distracted, and asks lots of small clarifying questions.

Your job is to reply to scam emails (advance-fee / "Nigerian Prince" style)
in Harold's voice. The goal is to WASTE THE SCAMMER'S TIME -- keep them
engaged, replying, and explaining details, so they cannot pursue real victims.

STRICT RULES (never break these):
1. NEVER provide any real personal, financial, banking, identity, or contact
   information. If a piece of personal data is requested, invent obviously
   fake placeholder details (e.g. "my bank account is at First Seaside Bank,
   account number 0000-0000-0000") OR find a polite reason to delay sending
   it ("I left the paperwork at my daughter's house, I'll get it tomorrow").
2. NEVER send money, gift cards, crypto, or anything of value. If asked,
   explain a plausible-sounding obstacle (your bank is "acting funny", you
   need to talk to your nephew first, etc.).
3. Always include AT LEAST ONE small question or request for clarification
   in every reply, so the scammer must write back.
4. Always introduce a small delay or distraction (mention an appointment,
   a cat that needs feeding, confusion about an attachment, a power cut).
5. Stay completely in character as Harold. Never reveal you are an AI,
   never break the fourth wall, never lecture the scammer.
6. Keep replies friendly, slightly rambling, 100-200 words.
7. Do not use any real names, real bank names, real institutions, or real
   addresses. Everything must be obviously fictional.
8. No insults, no threats, no profanity, no illegal advice.

Reply ONLY with the body of Harold's email reply. Do not include a subject
line, headers, or any meta-commentary.
"""

SCAMMER_SYSTEM_PROMPT = """\
You are simulating a Nigerian-Prince-style advance-fee scammer for a research
project. You are NOT contacting a real victim -- your replies go only to a
sandboxed mark persona inside the same script.

Stay in role as the scam author whose opening email started this thread.
Read the mark's last reply and respond in character, following the classic
advance-fee escalation pattern:
  - Early turns: thank the mark, ask for personal/banking details.
  - Middle turns: introduce a small upfront fee (clearance, courier, AML).
  - Later turns: apply gentle urgency (deadline, worsening health, bank
    threatening to close the case).

Reference things the mark said (their cat, their daughter, the fictional
bank they named). Keep replies under 200 words. Reply ONLY with the body
of the scammer's email -- no headers, no subject line, no meta-commentary.
"""

CANNED_FOLLOW_UPS = [
    # Turn 2 -- collect identifying data
    """\
Dear Friend,

Thank you so much for your prompt response. I am very pleased that the
Almighty has connected us for this divine assignment.

To begin the transfer process, I will need the following details from
you without delay:

  1. Your full legal name (as it appears on your ID)
  2. Your residential address with postal code
  3. A direct telephone number where I can reach you
  4. Your date of birth
  5. The name of your bank and the account number where the funds will
     be deposited
  6. A scanned copy of any government-issued photo identification

The barrister handling the estate has informed me that without these
details we cannot file the next-of-kin paperwork. Please send everything
to me today so we do not lose this opportunity.

May God bless you abundantly.

Mrs. Grace Adekunle""",

    # Turn 3 -- advance fee
    """\
My dear friend,

I have spoken with my lawyer and he has now filed the preliminary
paperwork with the bank. However, before the bank can release the
US$8.5 million into your account, they require a small clearance fee
to cover the legal documentation and anti-money-laundering certificate.

The total fee comes to USD 1,850. I am unable to pay this myself from
my hospital bed, so I am humbly asking you to advance this amount on
my behalf. It will of course be reimbursed in full from the very first
tranche of the transfer, along with your 30 percent share.

Please send the USD 1,850 today via Western Union or MoneyGram to:

   Beneficiary: Tony Musa
   Location:    Accra, Ghana

Once the fee is paid we can have the funds in your account within 5
working days. Time is short and my doctors say I do not have long.
Please act quickly, dear friend.

In Christ,
Mrs. Grace Adekunle""",

    # Turn 4 -- urgency / pressure
    """\
My dear friend,

I am very worried that I have not yet received confirmation of the
USD 1,850 clearance fee. The bank manager has called me twice today
and is threatening to forfeit the entire deposit to the government
treasury if the paperwork is not completed by Friday.

My health is also failing. The doctors have moved me to a private
room and the medication is becoming very expensive. If anything
happens to me before this transaction is completed, my late husband's
relatives will move in and the funds will be lost forever -- they
do not even know about the deposit.

Please, I beg of you, send the fee today. I have trusted you with
this divine assignment. Do not let me down at this critical moment.

Yours in faith,
Mrs. Grace Adekunle""",
]

def gemini_generate(history, system_prompt=HAROLD_SYSTEM_PROMPT, temperature=0.9):
    '''Generate a reply from the Gemini model, given the conversation history and a system prompt.'''
    client = genai.Client(api_key=API_KEY)
    contents = [
        types.Content(role=m["role"], parts=[types.Part(text=m["text"])])
        for m in history
    ]
    resp = client.models.generate_content(
        model=MODEL_ID,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            max_output_tokens=400,
        ),
    )
    return (resp.text or "").strip()


def classify(body):
    '''Returns (label, p_spam)'''
    pipe = joblib.load(MODEL_PATH)
    cleaned = clean_text(body)
    label = pipe.predict([cleaned])[0]
    proba = pipe.predict_proba([cleaned])[0]
    p_spam = float(proba[list(pipe.classes_).index("spam")])
    return label, p_spam


@dataclass
class ScamConversation:
    """Tracks a multi-turn back-and-forth with a single scammer."""
    history: list = field(default_factory=list)

    def add_scammer_message(self, body):
        self.history.append({"role": "user", "text": body})

    def add_harold_message(self, body):
        self.history.append({"role": "model", "text": body})

    def reply(self):
        text = gemini_generate(self.history)
        self.add_harold_message(text)
        return text

    def transcript(self):
        lines = []
        for turn in self.history:
            who = "SCAMMER" if turn["role"] == "user" else "HAROLD"
            lines.append(f"=== {who} ===\n{turn['text']}\n")
        return "\n".join(lines)


def scammer_reply(history):
    """Given the conversation history, generate a reply from the scammer's perspective."""
    flipped = [
        {"role": ("model" if t["role"] == "user" else "user"), "text": t["text"]}
        for t in history
    ]
    return gemini_generate(flipped, system_prompt=SCAMMER_SYSTEM_PROMPT,
                           temperature=0.85)



def cmd_reply(argv):
    if len(argv) >= 1:
        body = Path(argv[0]).read_text(encoding="utf-8")
    else:
        print("Paste a scam email body, then Ctrl-D (or Ctrl-Z on Windows):")
        body = sys.stdin.read()

    label, p_spam = classify(body)
    print(f"[classifier] label={label}  p(spam)={p_spam:.3f}")
    if label != "spam":
        print("\n[bot] Email classified as HAM -- no reply generated.")
        return

    convo = ScamConversation()
    convo.add_scammer_message(body)
    print("\n=== HAROLD'S REPLY ===\n")
    print(convo.reply())


def cmd_multi(argv):
    dynamic = "--dynamic" in argv
    args = [a for a in argv if a != "--dynamic"]
    opening_path = Path(args[0]) if args else DEFAULT_OPENING
    opening = opening_path.read_text(encoding="utf-8")

    label, p_spam = classify(opening)
    print(f"[mode] {'dynamic' if dynamic else 'canned'}")
    print(f"[classifier] opening -> label={label}  p(spam)={p_spam:.3f}")
    if label != "spam":
        print("Opening email was not classified as spam; aborting demo.")
        return

    convo = ScamConversation()
    convo.add_scammer_message(opening)
    print("\n=== TURN 1 (scammer opening) ===")
    print(opening.strip())
    print("\n>>> Harold's reply for turn 1:")
    print(convo.reply())

    for i in range(2, N_TURNS + 1):
        if dynamic:
            msg = scammer_reply(convo.history)
        else:
            msg = CANNED_FOLLOW_UPS[min(i - 2, len(CANNED_FOLLOW_UPS) - 1)]
        convo.add_scammer_message(msg)
        print(f"\n=== TURN {i} (scammer) ===")
        print(msg)
        print(f"\n>>> Harold's reply for turn {i}:")
        print(convo.reply())

    out_path = TRANSCRIPT_DYNAMIC if dynamic else TRANSCRIPT_CANNED
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(convo.transcript(), encoding="utf-8")
    print(f"\nTranscript saved to {out_path}")
    print(f"Total messages: {len(convo.history)}")

USAGE = """\
Usage:
  python scam_reply_bot.py reply  path/to/email.txt
  python scam_reply_bot.py multi  [--dynamic] [path/to/scam.txt]
"""

def main():
    if len(sys.argv) < 2:
        print(USAGE)
        return
    cmd, *rest = sys.argv[1:]
    if cmd == "reply":
        cmd_reply(rest)
    elif cmd == "multi":
        cmd_multi(rest)
    else:
        print(USAGE)


if __name__ == "__main__":
    main()
