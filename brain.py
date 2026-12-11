import os
import re
from dataclasses import dataclass
import config


@dataclass
class Reply:
    text: str
    end: bool = False
    notify: str = ""     # message for staff, if any


class Brain:
    """Rules first (fast, offline). Optional Claude fallback for anything else."""

    def __init__(self):
        self.client = None
        if config.USE_LLM:
            import anthropic
            self.client = anthropic.Anthropic()
        self.history = []

    def reset(self):
        self.history = []

    def respond(self, name, text):
        t = text.lower()
        who = name or "a visitor"

        if re.search(r"\b(bye|goodbye|thank you|thanks|that's all|that is all)\b", t):
            return Reply("You're welcome. Have a wonderful day!", end=True)

        for key, display in config.STAFF.items():
            if re.search(rf"\b{re.escape(key)}\b", t):
                return Reply(f"Sure, I'll let {display} know you've arrived. Please have a seat.",
                             end=True, notify=f"{who} is here to see {display}.")

        if re.search(r"\b(appointment|scheduled|booked|interview)\b", t):
            return Reply("Great. Who is your appointment with?")

        if re.search(r"\b(restroom|washroom|toilet|bathroom)\b", t):
            return Reply("The restrooms are down the corridor on your left.", end=False)

        if re.search(r"\b(wifi|wi-fi|internet|password)\b", t):
            return Reply("Please ask the front desk for the guest Wi-Fi details. I'll let them know.",
                         notify=f"{who} asked for guest Wi-Fi.")

        if re.search(r"\b(delivery|courier|package|parcel)\b", t):
            return Reply("Thanks. I'll notify someone to collect your delivery.", end=True,
                         notify=f"Delivery at reception (from {who}).")

        if self.client:
            return self._llm(name, text)

        return Reply("Sorry, I didn't quite get that. Who are you here to see?")

    def _llm(self, name, text):
        system = (f"You are the voice receptionist at {config.COMPANY_NAME}. "
                  f"The visitor's name is {name or 'unknown'}. Reply in 1-2 short spoken sentences, "
                  "no markdown or lists. If they want a person, say you'll notify them.")
        self.history.append({"role": "user", "content": text})
        try:
            r = self.client.messages.create(model=config.LLM_MODEL, max_tokens=150,
                                            system=system, messages=self.history[-8:])
            reply = r.content[0].text.strip()
        except Exception as e:
            print("LLM error:", e)
            return Reply("Sorry, I'm having trouble. I'll let someone know you're here.",
                         end=True, notify=f"{name or 'A visitor'} needs help at reception.")
        self.history.append({"role": "assistant", "content": reply})
        return Reply(reply)
