import numpy as np
from collections import deque

def euclidean(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def eye_aspect_ratio(eye):
    A = euclidean(eye[1], eye[5])
    B = euclidean(eye[2], eye[4])
    C = euclidean(eye[0], eye[3])
    if C == 0:
        return 0
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    A = euclidean(mouth[2], mouth[6])
    B = euclidean(mouth[3], mouth[5])
    C = euclidean(mouth[0], mouth[4])
    if C == 0:
        return 0
    return (A + B) / (2.0 * C)

class Smoother:
    def __init__(self, size=5):
        self.buf = deque(maxlen=size)

    def add(self, v):
        self.buf.append(v)

    def mean(self):
        if not self.buf:
            return 0
        return sum(self.buf) / len(self.buf)
