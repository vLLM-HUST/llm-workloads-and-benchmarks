"""Select only among requests already released by the arrival loop."""

from collections import Counter


class Dispatch:
    def __init__(self, keys, window, age):
        self.keys = keys
        self.window = window
        self.age = age
        self.pending = []
        self.skips = Counter()
        self.previous = None

    def add(self, index, arrival):
        self.pending.append((index, arrival))

    def take(self, now):
        position = 0
        if self.keys and now - self.pending[0][1] < self.age:
            keys = [self.keys[i] for i, _ in self.pending[: self.window]]
            target = (
                self.previous
                if self.previous in keys
                else Counter(keys).most_common(1)[0][0]
            )
            position = keys.index(target)
            self.previous = target
        else:
            self.previous = None
        for older, _ in self.pending[:position]:
            self.skips[older] += 1
        index, arrival = self.pending.pop(position)
        return index, arrival, self.skips.pop(index, 0)
