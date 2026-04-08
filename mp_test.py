import mediapipe as mp
print(mp.__version__)
print(hasattr(mp, 'solutions'))

from mediapipe.tasks.python import vision
print('vision module loaded')
print([n for n in dir(vision) if not n.startswith('_')])
