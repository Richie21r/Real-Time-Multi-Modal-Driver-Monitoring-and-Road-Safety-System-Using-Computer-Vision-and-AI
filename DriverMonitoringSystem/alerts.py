import pygame

class AlertSystem:
    def __init__(self, sound_file=None):
        pygame.mixer.init()
        self.sound = None
        if sound_file:
            try:
                self.sound = pygame.mixer.Sound(sound_file)
            except Exception as e:
                print('Could not load sound:', e)

    def beep(self):
        if self.sound:
            self.sound.play()
        else:
            print('\a')  # simple beep in console

    def alert_once(self):
        self.beep()
