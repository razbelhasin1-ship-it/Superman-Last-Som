"""What every sound file must be: length, channels, level, and how the game should place it.

The builder, the checker and manifest.json all read this table, so there is one list to keep right.

Levels
    loops       programme loudness in LUFS (`lufs`)
    one-shots   true peak in dBFS (`peak`); numbered variants share one loudness so none jumps out
`volume_db` is a starting point for the mix, not a correction of the file.
`unit_size` / `max_distance` are metres for AudioStreamPlayer3D with inverse-distance attenuation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

BEDS, LOOPS = -26.0, -22.0


@dataclass(frozen=True)
class Sound:
    name: str                 # path under assets/audio without extension
    module: str               # module in this folder whose SOUNDS renders it
    category: str
    seconds: tuple            # (min, max) length; equal for loops
    channels: int = 1
    loop: bool = False
    lufs: float | None = None
    peak: float | None = None
    volume_db: float = 0.0
    unit_size: float | None = None
    max_distance: float | None = None
    ext: str = "wav"
    quality: float = 0.42     # Vorbis VBR, 0..1
    family: str = ""          # numbered variants of one event
    squeeze: float = 0.0      # dB of peak limiting spent on evening out a set of spiky variants
    extra: dict = field(default_factory=dict)

    @property
    def file(self) -> str:
        return f"{self.name}.{self.ext}"

    @property
    def spatial(self) -> bool:
        return self.unit_size is not None


TABLE: list[Sound] = []


def _loop(module, category, name, seconds, channels=1, lufs=LOOPS, volume_db=0.0, at=None, quality=0.42, **extra):
    TABLE.append(Sound(name, module, category, (seconds, seconds), channels, True, lufs, None, volume_db,
                       *(at or (None, None)), ext="ogg", quality=quality, extra=extra))


def _shot(module, category, name, seconds, volume_db=0.0, at=None, peak=-3.0, count=0, channels=1, ext=None, quality=0.45, squeeze=None, **extra):
    lo, hi = seconds if isinstance(seconds, tuple) else (seconds, seconds)
    ext = ext or ("ogg" if hi >= 1.5 else "wav")
    squeeze = squeeze if squeeze is not None else (1.5 if count else 0.0)
    for i in range(1, max(count, 1) + 1):
        TABLE.append(Sound(f"{name}_{i}" if count else name, module, category, (lo, hi), channels, False, None, peak, volume_db,
                           *(at or (None, None)), ext=ext, quality=quality, family=name if count else "", squeeze=squeeze,
                           extra=extra))


# -- flight -----------------------------------------------------------------------------------
_loop("wind", "flight", "wind_hover", 14, 2, volume_db=-8)
_loop("wind", "flight", "wind_low", 12, 2, volume_db=-3)
_loop("wind", "flight", "wind_mid", 10, 2, volume_db=-4)
_loop("wind", "flight", "wind_high", 8, 2, volume_db=-9)
_loop("wind", "flight", "canyon_rush", 6, 2, volume_db=-7)
_shot("flight", "flight", "whoosh_pass", (0.40, 0.80), -4, count=4)
_loop("flight", "flight", "cape_flutter", 5, volume_db=-10)
_shot("flight", "flight", "cape_snap", (0.20, 0.50), -7, count=4)
_shot("flight", "flight", "launch_soft", (0.7, 1.2), -7, peak=-4)
_shot("flight", "flight", "launch_hard", 1.4, 0)
_shot("flight", "flight", "brake_whoomp", (0.8, 1.2), -3)
_shot("flight", "flight", "sonic_boom", 3.0, 0, channels=2, quality=0.5)
_shot("flight", "flight", "land_soft", (0.4, 0.7), -4, count=2, peak=-4, squeeze=3.0)
_shot("flight", "flight", "land_heavy", (1.0, 1.45), 0)
_shot("flight", "steps", "step_stone", (0.2, 0.4), -5, (5, 40), count=6, peak=-4, squeeze=3.0)
_shot("flight", "steps", "step_grass", (0.2, 0.4), -9, (5, 35), count=4, peak=-5)
_shot("flight", "steps", "step_metal", (0.4, 0.7), -7, (5, 45), count=4, peak=-4)
_shot("flight", "steps", "step_ice", (0.25, 0.5), -5, (5, 40), count=3, peak=-4, squeeze=3.0)
_loop("flight", "flight", "superspeed", 4, 2, volume_db=-6)

# -- powers -----------------------------------------------------------------------------------
_shot("powers", "powers", "heat_start", 0.35, -4, then="heat_loop", then_at=0.22)
_loop("powers", "powers", "heat_loop", 4, volume_db=-2, pitch_range=[0.9, 1.25])
_shot("powers", "powers", "heat_end", 0.50, -8, peak=-4, after="heat_loop", loop_fade=0.05)
_loop("powers", "powers", "sizzle", 4, volume_db=-2, at=(14, 260))
_loop("powers", "powers", "steam_hiss", 4, volume_db=-4, at=(10, 200))
_shot("powers", "powers", "cool_tick", (0.15, 0.3), -10, (3, 35), count=3, peak=-6)
_shot("powers", "powers", "gale_start", (0.4, 0.7), -6, then="gale", then_at=0.32)
_loop("powers", "powers", "gale", 5, volume_db=-3)
_shot("powers", "powers", "gale_end", (0.6, 1.0), -10, peak=-4, after="gale", loop_fade=0.08)
_loop("powers", "powers", "frost", 5, volume_db=-4)
_shot("powers", "powers", "frost_end", (0.7, 1.1), -10, peak=-4, after="frost", loop_fade=0.08)
_shot("powers", "powers", "ice_crackle", (0.35, 0.95), -3, (8, 110), count=4, peak=-4, squeeze=5.0)
_shot("powers", "powers", "ice_break", (1.0, 1.45), -1, (10, 180), count=2)
_shot("powers", "powers", "lift_creak", (0.9, 1.45), -10, (6, 90), count=3, peak=-4)
_shot("powers", "powers", "car_settle", (1.0, 1.45), -2, (8, 140))
_shot("powers", "powers", "crash", (1.2, 1.48), -1, (18, 450), count=3)
_loop("powers", "powers", "scrape", 3, volume_db=-4, at=(8, 140))
_shot("powers", "powers", "throw_whoosh", (0.8, 1.2), -7)
_shot("powers", "powers", "ricochet", (0.2, 0.35), -6, (4, 50), count=3, peak=-6)
_shot("powers", "powers", "xray_on", (0.5, 0.7), -11, peak=-6, then="xray_loop", then_at=0.30)
_loop("powers", "powers", "xray_loop", 4, 2, volume_db=-11)
_shot("powers", "powers", "xray_off", (0.4, 0.7), -14, peak=-6, after="xray_loop", loop_fade=0.10)
_shot("powers", "powers", "far_in", (0.4, 0.6), -11, peak=-6)
_shot("powers", "powers", "far_out", (0.35, 0.6), -12, peak=-6)
_shot("powers", "powers", "listen_on", (0.5, 0.8), -11, peak=-6, then="listen_loop", then_at=0.35)
_loop("powers", "powers", "listen_loop", 6, 2, volume_db=-10, quality=0.75)
_shot("powers", "powers", "listen_off", (0.4, 0.7), -13, peak=-6, after="listen_loop", loop_fade=0.12)

# -- districts --------------------------------------------------------------------------------
_loop("beds", "ambience", "amb_harbor", 22, 2, BEDS, -2, quality=0.36)
_loop("beds", "ambience", "amb_civic", 20, 2, BEDS, -3, quality=0.36)
_loop("beds", "ambience", "amb_park", 24, 2, BEDS, -4, quality=0.36)
_loop("beds", "ambience", "amb_residential", 22, 2, BEDS, -4, quality=0.36)
_loop("beds", "ambience", "amb_downtown", 20, 2, BEDS, -2, quality=0.36)
_loop("beds", "ambience", "amb_industrial", 20, 2, BEDS, -2, quality=0.36)
_loop("beds", "ambience", "amb_country", 24, 2, BEDS, -5, quality=0.36)
_loop("beds", "ambience", "amb_altitude", 18, 2, BEDS - 4, -5, quality=0.55)

# -- city, placed in the world ----------------------------------------------------------------
_loop("city", "city", "traffic_near", 8, volume_db=-6, at=(12, 220))
_loop("city", "city", "engine_car", 3, volume_db=-7, at=(5, 70))
_loop("city", "city", "engine_bus", 3, volume_db=-7, at=(7, 100))
_shot("city", "city", "bus_air", 1.2, -6, (6, 70), peak=-4)
_shot("city", "city", "horn", (0.5, 1.2), -7, (14, 260), count=4, peak=-4)
_loop("city", "city", "train", 6, volume_db=-2, at=(16, 450))
_shot("city", "city", "train_horn", (1.8, 2.4), -5, (35, 1200))
_loop("city", "city", "ferry_engine", 5, volume_db=-6, at=(12, 260))
_shot("city", "city", "ferry_horn", 4.0, -3, (80, 3000))
_shot("city", "city", "gull", (0.6, 1.49), -12, (10, 200), count=5, peak=-4, ext="wav")
_loop("city", "city", "crowd", 10, volume_db=-8, at=(8, 90))
_shot("city", "city", "cross_beep", 0.12, -18, (4, 45), peak=-6)
_loop("city", "city", "steelworks", 10, volume_db=-3, at=(25, 600))
_loop("city", "city", "fountain", 6, volume_db=-6, at=(7, 120))
_loop("city", "city", "water_lap", 8, volume_db=-8, at=(5, 70))
_loop("city", "city", "wake", 4, volume_db=-5, at=(8, 150))
_shot("city", "city", "splash", (1.0, 1.48), -2, (8, 150), count=2)
_loop("city", "city", "flag_flap", 4, volume_db=-12, at=(5, 60))
_loop("city", "city", "roof_fan", 3, volume_db=-12, at=(5, 60))

# -- bells ------------------------------------------------------------------------------------
_shot("bells", "bells", "bell_great", 11.0, 0, (80, 2800), quality=0.5)
_shot("bells", "bells", "bell", 4.0, -2, (40, 1200), count=8, peak=-4, quality=0.45)
_loop("bells", "bells", "bell_hum", 8, volume_db=-9, at=(30, 500))
_shot("bells", "bells", "chime_quarter", (6.5, 7.8), -2, (50, 1800), quality=0.5)

# -- interface --------------------------------------------------------------------------------
_shot("ui", "ui", "ui_tap", (0.08, 0.2), -8, peak=-6)
_shot("ui", "ui", "ui_confirm", (0.3, 0.7), -10, peak=-6)
_shot("ui", "ui", "ui_open", (0.25, 0.5), -10, peak=-6)
_shot("ui", "ui", "ui_close", (0.25, 0.5), -10, peak=-6)
_shot("ui", "ui", "suit_swap", (0.6, 1.1), -7, peak=-4)
_loop("beds", "music", "menu_bed", 48, 2, BEDS - 2, -4, quality=0.40)

# -- voices -----------------------------------------------------------------------------------
TABLE.append(Sound("voice/opening_line", "opening", "voice", (1.6, 2.0), 1, False, -17.0, None, 0.0, ext="wav"))
_VOICES = (("talk", 14, (5, 60), -3, (2.0, 5.05)), ("radio", 3, (3, 40), -5, (2.0, 5.05)), ("ferry", 2, (14, 180), -3, (2.0, 5.05)),
           ("train", 3, (6, 60), -4, (2.0, 5.05)), ("hail", 6, (7, 70), -1, (1.2, 5.05)))
for _kind, _count, _at, _vol, _len in _VOICES:
    for _i in range(1, _count + 1):
        TABLE.append(Sound(f"voice/{_kind}_{_i:02d}", "voice", "voice", _len, 1, False, -21.0, None, _vol, *_at, ext="ogg", quality=0.32,
                           family=f"voice/{_kind}"))

BY_NAME = {s.name: s for s in TABLE}
BUDGET_BYTES = 14_000_000
CEILING_DB = -1.0            # true peak nothing may pass once decoded
