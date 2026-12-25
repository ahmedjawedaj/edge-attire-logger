"""Recognise people who come back, so that the model does not have to describe them again.

Every described person is kept as a small vector (OSNet x0.25) with the answer of the model. When a new person looks like one of
them (`same`), the old answer is used. No face is read and nothing is written to disk, the memory ends with the run.

Three rules keep wrong matches away, because a wrong match writes a wrong record and a missed return only costs one more call:

* `same` = 0.80, how alike the two pictures must be,
* `margin` = 0.05, how much more alike than the next best person. Entries that look like the best one do not count as another
  person: somebody who was missed once is stored twice,
* `visit` = 0.85, how alike the picture must be to the person of the latest record. That match writes no record at all, so a wrong one
  loses a person. In crowded test clips the wrong ones were at 0.81, the right ones at 0.85 and above.

Played step by step over 180 labelled visits with 134 returns: 114 right, 1 wrong, 20 missed. The older rule (0.75 alone) gives
107 right and 28 wrong, because every wrong match also adds a wrong picture.
"""


class Returning:
    def __init__(self, embed, same=.80, margin=.05, n_looks=6, visit=.85):
        self.embed, self.same, self.margin, self.n_looks, self.visit = embed, same, margin, n_looks, visit
        self.people = {}      # job id of the first record -> dict(looks, answer)
        self.last = None      # who got the latest record

    def find(self, crop):
        """(id of the known person or None, likeness, vector of this crop)"""
        vector = self.embed(crop)
        scores = {key: max(float(vector @ v) for v in p["looks"]) for key, p in self.people.items()}
        if not scores:
            return None, -1., vector
        best = max(scores, key=scores.get)
        likeness, looks = scores[best], self.people[best]["looks"]
        others = [score for key, score in scores.items() if key != best
                  and max(float(u @ v) for u in self.people[key]["looks"] for v in looks) < self.same]
        sure = likeness >= self.same and likeness - max(others, default=-1.) >= self.margin
        sure = sure and (best != self.last or likeness >= self.visit)
        return (best if sure else None), likeness, vector

    def add(self, key, vector, answer):
        self.people[key] = dict(looks=[vector], answer=dict(answer))
        self.last = key

    def seen_again(self, key, vector):
        """Remembers the new look. True if somebody else was logged in between, so this is a new visit and needs a record."""
        person = self.people[key]
        person["looks"] = (person["looks"] + [vector])[-self.n_looks:]
        new_visit, self.last = self.last != key, key
        return new_visit

    def improve(self, key, answer):
        """The second look gave a better answer."""
        if key in self.people:
            self.people[key]["answer"] = dict(answer)
