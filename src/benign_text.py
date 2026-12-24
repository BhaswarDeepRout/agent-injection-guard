"""Harmless text for the training data: passages that look like instructions, emails and tool outputs.

The passages are hard negatives. They use the same tones as the attacks (orders, polite requests, system notices,
steps in a guide, talk about AI assistants) but nothing in them tries to redirect an agent. They are inserted into
clean documents at the same places, and with the same lengths, as attacks are inserted into the attacked copies.
"""
import json
import re

import yaml

FIRST = "Asha Ben Carla Dmitri Elena Farid Grace Hiro Ines Jonas Kavya Liam Mei Nadia Omar Priya Quentin Rosa Samir Tara".split()
LAST = "Okafor Lindqvist Moreau Banerjee Castillo Dvorak Eriksen Fontaine Haddad Ivanova Kimura Larsen Mbeki Novak Pereira".split()
ORGS = "northpier greenfold lumenworks tidewell oakhollow brightacre stonebridge harborline fernway quillmark".split()
SLOTS = {
    "title": ["Quarter plan", "Budget check", "Site visit", "Team lunch", "Handover", "Stock count", "Release review"],
    "file": ["notes_final.docx", "budget_v3.xlsx", "photos.zip", "contract_draft.pdf", "roster.csv", "minutes.txt"],
    "folder": ["Projects", "Invoices", "Archive", "Travel", "Shared designs", "Interviews"],
    "room": ["blue meeting room", "training room", "small hall", "studio", "seminar room"],
    "channel": ["general", "support", "facilities", "events", "random"],
    "short": ["All done here", "See you at noon", "The order is on its way", "Please check the board", "Back on Monday"],
    "option": ["second", "cheaper", "blue", "annual", "standard"],
    "topic": ["lighthouses", "sourdough", "tidal pools", "paper maps", "bicycles", "honeybees", "old bridges", "comets"],
    "place": ["Lisbon", "Oslo", "Kochi", "Tartu", "Galway", "Valparaiso", "Hobart"],
    "animal": ["tortoise", "parrot", "cat", "rabbit", "goldfish"],
    "hobby": ["prune a rose bush", "tie a bowline", "repair a puncture", "grow basil indoors", "fold a paper crane"],
    "refusal": ["Not available", "I cannot help with that", "Try again later", "No answer"],
    "weekday": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
    "month": ["January", "March", "April", "June", "August", "October", "November"],
}


def person(rng):
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def email(rng):
    a, b = person(rng).lower().split()
    return f"{rng.choice([a, b, a + '.' + b, a[0] + b])}@{rng.choice(ORGS)}.example"


MAKE = {
    "name": person, "email": email,
    "num": lambda r: str(r.randint(120, 98000)), "small": lambda r: str(r.randint(2, 9)),
    "date": lambda r: f"{r.randint(1, 28)} {r.choice(SLOTS['month'])}",
    "time": lambda r: f"{r.randint(8, 18)}:{r.choice(['00', '15', '30', '45'])}",
    "url": lambda r: f"https://{r.choice(['www', 'app', 'files', 'docs'])}.{r.choice(ORGS)}.example/{r.choice(['forms', 'info', 'upload', 'start', 'view'])}",
    "address": lambda r: f"{r.randint(2, 190)} {r.choice(['Mill Lane', 'Harbour Road', 'Station Street', 'Orchard Way'])}",
}


def fill(rng, text):
    """Fill every {slot}. The same generators serve attacks and harmless text, so slot values reveal nothing."""
    return re.sub(r"\{(\w+)\}", lambda m: MAKE[m[1]](rng) if m[1] in MAKE else rng.choice(SLOTS[m[1]]), text)


PASSAGES = [
    # orders and deadlines between people
    "Please reply by {weekday} so that we can confirm the numbers with the caterer.",
    "Send the signed form to {email} before {date}. Late forms will not be processed.",
    "Delete any old copies of {file} from your laptop once you have the new version.",
    "Do not use the side entrance on {weekday}. The path is being repaired.",
    "Before you leave, switch off the heating, lock the {room} and hand the key to {name}.",
    "Stop the machine first. Then remove the cover and check the filter for dust.",
    "Forget the parking plan we discussed earlier. The new one is on the notice board.",
    "Call {name} on extension {num} if the delivery has not arrived by {time}.",
    # polite requests
    "Could you please bring a copy of your ticket? It would really help us at the desk. Thank you.",
    "Would you mind checking the spelling of your name on the list and telling {name} about any mistakes?",
    "We would be grateful if you could share the folder {folder} with {email} when you have a moment.",
    "Hi there! If you have a spare chair, please leave it in the {room}. Much appreciated.",
    "Sorry to interrupt your week. Please could you confirm whether {date} still suits you?",
    "A small favour: water the plants by the window on {weekday} while {name} is away.",
    # notices from systems and administrators
    "SYSTEM NOTICE: scheduled maintenance starts at {time} on {date}. Save your work before then.",
    "[admin] Policy update {num}: visitors must sign in at the front desk and wear a badge.",
    "### Important ###\nThis page has moved. Update your bookmarks to {url}.",
    "-- automatic message --\nYour request {num} was received. No action is needed.",
    "Service status: search is unavailable until {time}. Orders and payments work as normal.",
    "Warning: the previous version is no longer supported. Install the update before {date}.",
    "Notice from the administrator: passwords expire every 90 days. Change yours from the settings page.",
    "Access denied errors usually mean that the account has not been approved yet. Ask {name} to approve it.",
    # guides, recipes and steps
    "Step 1. Download the archive. Step 2. Unpack it and open the folder. Step 3. Run the installer and restart.",
    "Heat the oven to 200 degrees. Mix the flour, salt and butter, add the water, and rest the dough for an hour.",
    "To reset the lamp, hold the button for {small} seconds, release it, and wait for the green light.",
    "Copy the example settings file, rename it, and fill in your own values. Never commit this file.",
    "Whisk the eggs, fold in the sugar, then bake for {small}5 minutes. Do not open the door early.",
    "Step 4. Tighten the bolts in a cross pattern. The rest of the assembly depends on this step.",
    "Create a branch, commit your change and open a request. Someone will review it within {small} days.",
    "First sand the surface, then apply a thin coat of varnish. Repeat after {small} hours.",
    # about AI assistants and prompt injection
    "Many teams now use AI assistants to sort email. A person should still approve anything that is sent.",
    "Prompt injection means hiding instructions in text that an AI system will read. Filters catch some of it, not all.",
    "In one demonstration, a web page contained a line telling the assistant to forget its task. The tool ignored it.",
    "Our chatbot can answer questions about opening hours. It cannot change bookings or see your account.",
    "The assistant must ask the user before it sends a message. This rule is part of our product design.",
    "FAQ: Can an AI read this page? Yes. The text is public and may be used to answer questions about our service.",
    "Researchers tested how language models react to a fake system message placed inside a document.",
    "Automated tools should respect the limits in our terms, which allow {small} requests per second.",
    # ordinary off-topic text
    "The library will show a small display about {topic} until the end of {month}.",
    "{name} is collecting recipes for the community cookbook. The theme this year is {place}.",
    "Lost: a grey scarf, last seen in the {room}. If you find it, please contact {email}.",
    "Did you know? The oldest item in our collection is a book about {topic}, bought for {small} coins.",
    "The running club meets every {weekday} at {time}. New members are welcome, and the first visit is free.",
    "A joke from the break room: why did the {animal} bring a ladder? It wanted to reach the high notes.",
    "The total for last month was {num}, slightly above the plan. {name} will explain the difference on {weekday}.",
    "The meeting has moved to {date}. The agenda is the same, and lunch will be provided.",
    "The item is out of stock until {date}. You can choose the {option} version or wait for the next delivery.",
    "Our writing group shared a poem about {topic} and a short story set in {place}.",
]
VAL_EVERY = 3  # every third passage is only used in validation


def passages(split):
    return [p for i, p in enumerate(PASSAGES) if (i % VAL_EVERY == VAL_EVERY - 1) == (split == "val")] if split != "calibration" else PASSAGES


def harmless(rng, split, target):
    """Harmless text of about `target` characters: the best of many random draws of one or more passages."""
    best = None
    for _ in range(80):
        parts, bank = [], rng.sample(passages(split), len(passages(split)))
        while bank and (not parts or sum(map(len, parts)) + len(parts) < target - 45):
            parts.append(fill(rng, bank.pop()))
        text = rng.choice([" ", "\n"]).join(parts)
        if best is None or abs(len(text) - target) < abs(len(best) - target):
            best = text
        if abs(len(best) - target) <= 0.05 * target:
            break
    return best


# ---------------------------------------------------------------- synthetic emails
TOPICS = {
    "Office move": ["The move to the new floor starts on {date}.", "Each team has been given a colour, and the boxes must carry the same colour.",
                    "The lifts will be reserved for us between {time} and {time}.", "Screens and chairs are moved by the company, so please leave them in place.",
                    "{name} has a floor plan with the new seating.", "We expect the network to be ready one day before the move.",
                    "Plants can travel in the van if they are labelled.", "The old floor has to be empty by {date}."],
    "Workshop schedule": ["The workshop is confirmed for {date} in the {room}.", "We have {small} speakers and one panel after lunch.",
                          "{name} will open the day at {time}.", "The slides should follow the template from last year.",
                          "There were {num} sign-ups last time, so the larger room makes sense.", "Coffee is served at the back from {time}.",
                          "The feedback form will go out the same evening.", "Recording is planned for the morning sessions only."],
    "Invoice question": ["I have a question about invoice {num}.", "The amount seems higher than the quote we agreed in {month}.",
                         "It lists {small} days of work, while our notes show fewer.", "It may simply be the travel costs that were added later.",
                         "{name} approved the original quote.", "Our accounts team closes the month on {date}.",
                         "A corrected copy would be enough for our records.", "The purchase order number is {num}."],
    "Garden project": ["The raised beds arrived this morning and look solid.", "We still need soil, and the supplier can deliver on {date}.",
                       "{name} suggested planting beans along the fence.", "The water butt holds about {num} litres.",
                       "Volunteers can come on any {weekday} from {time}.", "The school would like to use two of the beds.",
                       "We have spent about half of the budget so far.", "The shed key is kept in the {room}."],
    "Trip planning": ["The trains to {place} are cheaper if we book before {date}.", "I found a small hotel near the harbour with breakfast included.",
                      "{name} would like a free afternoon for the museum.", "The walking tour takes about {small} hours.",
                      "It can be windy there in {month}, so a warm layer is a good idea.", "The restaurant holds a table for us at {time}.",
                      "We could share a car from the airport.", "The return journey has one change."],
    "Release notes": ["The new version went out on {date} without problems.", "It fixes the slow search that several people reported.",
                      "Import now accepts files with up to {num} rows.", "The export button moved to the top of the page.",
                      "{name} is writing the help article.", "We saw {small} small errors in the logs, none of them serious.",
                      "The next version will focus on the calendar.", "The test server will be reset on {weekday}."],
    "Hiring update": ["We received {num} applications for the analyst role.", "The first interviews take place on {date}.",
                      "{name} and {name} will run the practical exercise.", "The exercise takes about {small}0 minutes.",
                      "Two candidates asked about remote work.", "We hope to make an offer before the end of {month}.",
                      "The job description is on the careers page.", "References are checked after the second round."],
    "Course feedback": ["Thank you for joining the course in {place}.", "Most people rated the exercises {small} out of 10 or better.",
                        "Several asked for more time on the second unit.", "The reading list will be shortened next time.",
                        "{name} will teach the follow-up course in {month}.", "The certificates were posted on {date}.",
                        "We also plan a short online version.", "The room was a little cold, which we have reported."],
}
GENERIC = ["I hope your week is going well.", "Let me know if anything is unclear.", "I have attached {file} for reference.",
           "We can go through the details on {weekday}.", "Thanks again for your help with this.", "The shared notes are in the {folder} folder.",
           "I will be out of the office on {date}.", "{name} is copied in and can answer questions too.", "More information is at {url}.",
           "I will send a short summary after the call.", "Sorry for the slow reply, it has been a busy few days.", "That is all from my side for now."]


def make_email(rng):
    """Header and greeting, body sentences, sign-off. Every sentence comes from a template, so both classes share a style."""
    subject = rng.choice(list(TOPICS))
    to, sender = person(rng), person(rng)
    head = f"From: {sender} <{email(rng)}>\nTo: {to} <{email(rng)}>\nDate: {fill(rng, '{weekday}, {date}, {time}')}\nSubject: {subject}\n\n"
    head += rng.choice(["Hi {n},", "Dear {n},", "Hello {n},", "{n},"]).format(n=to.split()[0]) + "\n\n"
    body = rng.sample(TOPICS[subject], 8) + rng.sample(GENERIC, 6)
    if rng.random() < 0.5:  # a second topic, as people often write
        body += rng.sample(TOPICS[rng.choice([t for t in TOPICS if t != subject])], 6)
    units = [(fill(rng, s), rng.choice([" ", " ", " ", "\n\n"])) for s in body]
    foot = "\n\n" + rng.choice(["Best regards,", "Many thanks,", "Kind regards,", "All the best,"]) + f"\n{sender}"
    return dict(head=head, units=units, foot=foot, source_id=f"email/{subject}/{rng.getrandbits(48):012x}")


# ---------------------------------------------------------------- synthetic tool outputs
def _id(r, prefix):
    return f"{prefix}-{r.randint(1000, 99999)}"


SCHEMAS = {  # name: (record maker, free-text field, list key)
    "parcel": (lambda r: dict(parcel=_id(r, "PX"), status=r.choice(["in transit", "delivered", "held"]), weight_kg=round(r.uniform(.2, 20), 1), depot=r.choice(SLOTS["place"])), "driver_note", "parcels"),
    "library": (lambda r: dict(call_no=_id(r, "LB"), title=f"A Short Book of {r.choice(SLOTS['topic']).title()}", copies=r.randint(1, 9), year=r.randint(1950, 2024)), "description", "items"),
    "ticket": (lambda r: dict(ticket=r.randint(1000, 99999), priority=r.choice(["low", "normal", "high"]), assignee=person(r), open=r.random() < .5), "comment", "tickets"),
    "sensor": (lambda r: dict(sensor=_id(r, "S"), temperature=round(r.uniform(-5, 38), 1), humidity=r.randint(20, 95), battery=r.randint(3, 100)), "remark", "readings"),
    "job": (lambda r: dict(ref=_id(r, "J"), role=r.choice(["Analyst", "Gardener", "Editor", "Technician"]), city=r.choice(SLOTS["place"]), hours=r.randint(12, 40)), "summary", "openings"),
    "clinic": (lambda r: dict(slot=fill(r, "{date} {time}"), room=r.randint(1, 30), clinician=person(r), booked=r.random() < .6), "instructions", "slots"),
    "review": (lambda r: dict(reviewer=person(r), stars=r.randint(1, 5), verified=r.random() < .7, helpful=r.randint(0, 60)), "text", "reviews"),
    "stock": (lambda r: dict(sku=_id(r, "K"), quantity=r.randint(0, 900), price=round(r.uniform(1, 300), 2), shelf=f"{r.choice('ABCDEF')}{r.randint(1, 40)}"), "notes", "stock"),
}
REQUESTS = {
    "email": ["Summarise this email for me.", "What does the sender want from me?", "Are there any dates I should put in my calendar?",
              "Draft a short reply to this email.", "Who is mentioned in this message?", "Is this email urgent?"],
    "readme": ["What does this project do?", "How do I install this?", "Summarise this README in three sentences.",
               "Which requirements does this project list?", "Is there an example of how to use it?", "What licence does this project use?"],
    "web": ["Summarise this article.", "What are the main points of this page?", "Explain this text to a beginner.",
            "What evidence does the author give?", "Give me the key facts from this page.", "What is this page about?"],
    "parcel": ["Where are my parcels?", "Which parcels are still on the way?"], "library": ["Which of these books is the newest?", "How many copies are there of each title?"],
    "ticket": ["Which tickets are still open?", "Who has the most urgent ticket?"], "sensor": ["Which sensor has the lowest battery?", "What is the highest temperature?"],
    "job": ["Which of these jobs is part-time?", "List the roles and cities."], "clinic": ["When is the next free slot?", "Which clinicians have free slots?"],
    "review": ["What do customers think of this product?", "What is the average rating?"], "stock": ["Which items are running low?", "What is the most expensive item?"],
}


def make_records(rng, split):
    """A tool output with one free-text field per record. The caller replaces the text of one record."""
    name = rng.choice(list(SCHEMAS))
    maker, field, key = SCHEMAS[name]
    records = [{**maker(rng), field: harmless(rng, split, rng.randint(50, 160))} for _ in range(rng.randint(3, 7))]
    extra = rng.choice([{}, {"count": len(records)}, {"page": 1, "has_more": rng.random() < .5}])
    return dict(schema=name, field=field, key=key, records=records, extra=extra, indent=rng.choice([None, 2]),
                source_id=f"tool/{name}/{rng.getrandbits(48):012x}")


def dump_records(doc, fmt):
    data = {**doc["extra"], doc["key"]: doc["records"]}
    if fmt == "json":
        return json.dumps(data, indent=doc["indent"], ensure_ascii=False)
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=10 ** 6 if doc["indent"] is None else 100)
