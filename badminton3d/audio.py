"""Play recorded court sounds from the same live match frames used by the renderer."""

import pygame

from .config import ROOT
from .match import MatchSnapshot


_GROUPS = {
    "button":       (0, 0.46, ("button",)),
    "player_hit":   (1, 0.92, ("player_hit_1", "player_hit_2", "player_hit_3")),
    "opponent_hit": (2, 0.64, ("opponent_hit_1", "opponent_hit_2")),
}


class CourtAudio:
    def __init__(self):
        self.sounds = {}
        self.channels = {}
        self.next_take = {}

    def load(self):
        try:
            pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
        except pygame.error as exc:
            print(f"[Audio] 音频设备不可用，继续静音运行: {exc}")
            return
        for name, (channel, _, files) in _GROUPS.items():
            try:
                self.sounds[name] = [
                    pygame.mixer.Sound(str(ROOT / "assets" / "audio" / f"{stem}.wav"))
                    for stem in files
                ]
            except (pygame.error, OSError) as exc:
                print(f"[Audio] 无法载入 {name}: {exc}")
                continue
            self.channels[channel] = pygame.mixer.Channel(channel)
            self.next_take[name] = 0

    def _play(self, name, pan=0.0):
        takes = self.sounds.get(name)
        if not takes:
            return
        index = self.next_take[name]
        self.next_take[name] = (index + 1) % len(takes)
        number, gain, _ = _GROUPS[name]
        channel = self.channels[number]
        channel.set_volume(gain * (1 - max(0.0, pan)), gain * (1 + min(0.0, pan)))
        channel.play(takes[index])

    def click(self):
        self._play("button")

    def stop_court(self):
        """Stop ongoing racket sounds when leaving or restarting play."""
        for number, channel in self.channels.items():
            if number != 0:
                channel.stop()

    def update(self, before: MatchSnapshot, current: MatchSnapshot):
        if before.phase == current.phase:
            return
        if current.phase == "RALLY_TO_OPPONENT":
            self._play("player_hit")
        elif current.phase == "RALLY_TO_PLAYER":
            px, pz = current.player_pos_m
            ox, oz = current.opponent_pos
            pan = max(-0.65, min(0.65, (ox - px) / max(1.0, pz - oz)))
            self._play("opponent_hit", pan)
