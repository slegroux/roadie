#!/usr/bin/env python3
"""Write a Live project (.als) from a yt2stems folder, without Live running.

    als_writer.py <stems_dir> [-o OUT.als] [--template T.als] [--start-bar 9]

An .als is gzipped XML. This takes your empty template, replaces its audio
tracks with one per stem, puts one warped arrangement clip on each, sets the
tempo and the track gain, and adds a locator per detected section — the same
result `roadie load` builds through the Live bridge, minus the bridge.

WHAT IS COPIED, NOT INVENTED. The structure of a track comes from the template's
own AudioTrack, so everything Live puts in a track that this does not know about
(routing, mixer, sends) is carried over as Live wrote it. The clip layout was read
off a Live 12.2.7 project that already held stems. Nothing here has been opened
in Live by this code: the first file you make needs one open to confirm.

IDS. Elements that Live addresses by id (automation and modulation targets) must
be unique across the whole set, so every cloned track gets fresh ones counted up
from the set's NextPointeeId, which is then moved past them. Track ids are a
separate pool, taken as max + 1.

FILE CHECKSUM. Live stores each sample's size and a 16-bit CRC and calls the
file missing when they disagree, even if the Path resolves. The CRC is CRC-16
(poly 0x8005, init 0, not reflected) of the first 16384 bytes; this reproduces
all 122 references, FLAC and WAV, in a project Live saved. Written as 0, the
first version of this file opened as "media files are missing".

SAMPLE PATHS. RelativePathType 3 means "inside the project folder" (Live writes
it for Samples/...); a set that is not in a Live project has no such base, and
Live reported every stem missing. Type 1, a path relative to the .als file, is
what Live 12 writes for a sample beside or above the set (e.g. a glacier.als
referencing ../Teho - Glacier 3000.mp3), so that is what this writes.

ENERGY LANES. Each stem track gets an empty Audio Effect Rack named "Energy"
(no chains, so it passes audio untouched) whose Macro 1 is automated with the
stem's mean power per bar: dB against the loudest bar of any stem, 0 at
ENERGY_RANGE_DB below it, 127 at it. The Main track gets the same lane for the
sum of the stems against its own loudest bar, MAIN_RANGE_DB deep. An unmapped macro changes no sound,
so the curves are a read-only map under each clip. The set opens in automation
mode with each track's lane set to its Energy macro, so they show straight away. The rack is copied from energy_rack.xml (a rack Live 12.2.7 saved).

REF TRACK. The original mix, found beside the stems folder (<name without
_stems>.wav/.flac/.aif/.aiff/.mp3/.m4a, or --ref FILE), is added as one more audio
track named REF, last in the set. The stems were split from that file, so it takes
the same start, trim and warp map. The track is muted (the mixer's Speaker, the
track activator, set false, as Live saves a muted track) and its clip stays
active: un-mute or solo it to compare. It is left out of the level reference, the
stem ordering and the energy lanes. --no-ref leaves it out.

KNOWN GAPS, each a guess to be corrected the first time Live says otherwise:
  * Clip colours are palette INDICES (not RGB like the bridge's), taken per stem
    name from a project Live produced. Unknown names get 0.
  * Clips use warp mode 0 (Beats) with the two-marker tempo map Live writes on
    import, or the measured warp map when the track drifts.
"""

import os
import sys

# Re-exec with the local .venv python if present, like the other scripts, so
# numpy/soundfile/librosa resolve when this is run through the roadie command.
_real_script = os.path.realpath(__file__)
_venv = os.path.join(os.path.dirname(_real_script), ".venv")
_venv_py = os.path.join(_venv, "bin", "python")
if os.path.realpath(sys.prefix) == os.path.realpath(_venv):
    os.environ.pop("ROADIE_REEXEC", None)    # arrived; later scripts may hop again
elif os.path.exists(_venv_py) and not os.environ.get("ROADIE_REEXEC"):
    os.environ["ROADIE_REEXEC"] = "1"        # one hop, whatever the venv looks like
    os.execv(_venv_py, [_venv_py] + sys.argv)

import argparse
import copy
import glob
import gzip
import math
import plistlib
import re
import string
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

DEFAULT_TEMPLATE = os.path.expanduser(
    "~/Music/Ableton/User Library/Templates/empty.als")

# Palette indices per stem, copied from a project Live itself saved.
COLOURS = {"drums_kick": 14, "bass": 14, "drums": 14, "drums_toms": 5,
           "drums_crash": 6, "drums_snare": 21, "drums_hh": 9, "drums_ride": 65,
           "synths": 4, "vocals": 5}
REF_NAME = "REF"
REF_COLOUR = 69
REF_EXTS = (".wav", ".flac", ".aif", ".aiff", ".mp3", ".m4a")
REF_LENGTH_TOL = 0.005       # seconds of difference from the stems before warning

ENERGY_RACK = os.path.join(os.path.dirname(_real_script), "energy_rack.xml")
ENERGY_RANGE_DB = 40.0       # quietest bar drawn above 0, below the loudest
# A mastered mix moves far less than a stem: on Off Gerlach 95% of bars sit within
# 6.1 dB of the loudest, so 40 dB drew Main as a flat line at the top. 12 dB puts
# the breakdown at about half height.
MAIN_RANGE_DB = 12.0
ENERGY_HOP = 2048            # samples per power reading
BEATS_PER_BAR = 4
PRE_ROLL = "-63072000"       # Live's time for an envelope's default value
# A track's shown automation lane names a device and a parameter by index. Read
# off the Off Gerlach set after Energy -> Energy was picked by hand and Live saved
# it: (1, 1) on every track whose only device is the rack; an untouched track came
# back as (2, 1), the mixer. So devices count from 1, and a rack's Macro 1 is its
# parameter 1 (0 is the device on/off switch).
LANE_FIRST_DEVICE = 1
LANE_MACRO_1 = 1
# Live treats a folder holding this (even empty) as a Live project, and saves a
# set inside it in place; a set outside any project gets a new "<name> Project"
# folder made around it on the first save.
PROJECT_INFO = "Ableton Project Info"

# Track ids and pointee ids are different pools; see the module docstring.
TRACK_TAGS = ("MidiTrack", "AudioTrack", "ReturnTrack", "MainTrack",
              "PreHearTrack")

CLIP = string.Template("""<AudioClip Id="${clip_id}" Time="${start}">
<LomId Value="0" />
<LomIdView Value="0" />
<CurrentStart Value="${start}" />
<CurrentEnd Value="${end}" />
<Loop>
<LoopStart Value="${trim}" />
<LoopEnd Value="${total}" />
<StartRelative Value="0" />
<LoopOn Value="false" />
<OutMarker Value="${total}" />
<HiddenLoopStart Value="0" />
<HiddenLoopEnd Value="${total}" />
</Loop>
<Name Value="${name}" />
<Annotation Value="" />
<Color Value="${colour}" />
<LaunchMode Value="0" />
<LaunchQuantisation Value="0" />
<TimeSignature>
<TimeSignatures>
<RemoteableTimeSignature Id="0">
<Numerator Value="4" />
<Denominator Value="4" />
<Time Value="0" />
</RemoteableTimeSignature>
</TimeSignatures>
</TimeSignature>
<Envelopes>
<Envelopes />
</Envelopes>
<ScrollerTimePreserver>
<LeftTime Value="0" />
<RightTime Value="0" />
</ScrollerTimePreserver>
<TimeSelection>
<AnchorTime Value="0" />
<OtherTime Value="0" />
</TimeSelection>
<Legato Value="false" />
<Ram Value="false" />
<GrooveSettings>
<GrooveId Value="-1" />
</GrooveSettings>
<Disabled Value="${disabled}" />
<VelocityAmount Value="0" />
<FollowAction>
<FollowTime Value="4" />
<IsLinked Value="true" />
<LoopIterations Value="1" />
<FollowActionA Value="4" />
<FollowActionB Value="0" />
<FollowChanceA Value="100" />
<FollowChanceB Value="0" />
<JumpIndexA Value="1" />
<JumpIndexB Value="1" />
<FollowActionEnabled Value="false" />
</FollowAction>
<Grid>
<FixedNumerator Value="1" />
<FixedDenominator Value="16" />
<GridIntervalPixel Value="20" />
<Ntoles Value="2" />
<SnapToGrid Value="true" />
<Fixed Value="false" />
</Grid>
<FreezeStart Value="0" />
<FreezeEnd Value="0" />
<IsWarped Value="true" />
<TakeId Value="0" />
<IsInKey Value="true" />
<ScaleInformation>
<Root Value="0" />
<Name Value="0" />
</ScaleInformation>
${wrapper}<SampleRef>
<FileRef>
<RelativePathType Value="1" />
<RelativePath Value="${relpath}" />
<Path Value="${path}" />
<Type Value="2" />
<LivePackName Value="" />
<LivePackId Value="" />
<OriginalFileSize Value="${size}" />
<OriginalCrc Value="${crc}" />
${hint}</FileRef>
<LastModDate Value="${mtime}" />
<SourceContext />
<SampleUsageHint Value="0" />
<DefaultDuration Value="${frames}" />
<DefaultSampleRate Value="${rate}" />
<SamplesToAutoWarp Value="0" />
</SampleRef>
<Onsets>
<UserOnsets />
<HasUserOnsets Value="false" />
</Onsets>
<WarpMode Value="0" />
<GranularityTones Value="30" />
<GranularityTexture Value="65" />
<FluctuationTexture Value="25" />
<TransientResolution Value="6" />
<TransientLoopMode Value="2" />
<TransientEnvelope Value="100" />
<ComplexProFormants Value="100" />
<ComplexProEnvelope Value="128" />
<Sync Value="true" />
<HiQ Value="true" />
<Fade Value="false" />
<Fades>
<FadeInLength Value="0" />
<FadeOutLength Value="0" />
<ClipFadesAreInitialized Value="true" />
<CrossfadeInState Value="0" />
<FadeInCurveSkew Value="0" />
<FadeInCurveSlope Value="0" />
<FadeOutCurveSkew Value="0" />
<FadeOutCurveSlope Value="0" />
<IsDefaultFadeIn Value="false" />
<IsDefaultFadeOut Value="false" />
</Fades>
<PitchCoarse Value="0" />
<PitchFine Value="0" />
<SampleVolume Value="1" />
<WarpMarkers>
${markers}
</WarpMarkers>
<SavedWarpMarkersForStretched />
<MarkersGenerated Value="true" />
<IsSongTempoLeader Value="false" />
</AudioClip>""")


# Live 12.4 writes two elements on an audio clip that 12.2.7 does not (read off a
# 12.4.6 project and diffed against a 12.2.7 one). Element order matters in Live's
# XML: the wrapper sits between ScaleInformation and SampleRef, the hint is the
# last child of FileRef. 12.3 was never measured; the threshold is the first
# version seen to write them, so a 12.3 template gets the older layout.
CLIP_WRAPPER_XML = '<AutomationEnvelopesListWrapper LomId="0" />\n'
CLIP_HINT_XML = '<SourceHint Value="" />\n'
NEW_CLIP_SCHEMA = (12, 4)


def set_live_version(root):
    """(major, minor, patch) of the Live that saved the set `root`, read from its
    <Ableton> header: Creator="Ableton Live 12.2.7", else MinorVersion="12.0_12203"
    (12.2.03). None when the header says neither (a hand-made fixture)."""
    m = re.search(r"Live (\d+)\.(\d+)(?:\.(\d+))?", root.get("Creator", ""))
    if m:
        return tuple(int(g or 0) for g in m.groups())
    m = re.search(r"_(\d\d)(\d)(\d\d)$", root.get("MinorVersion", ""))
    return tuple(int(g) for g in m.groups()) if m else None


def installed_live_version(pattern="/Applications/Ableton Live*.app"):
    """Version of the newest Live app installed, or None (none found, or its
    Info.plist unreadable): the check using it is advice, so it never fails."""
    found = []
    for app in glob.glob(pattern):
        try:
            with open(os.path.join(app, "Contents", "Info.plist"), "rb") as f:
                ver = plistlib.load(f)["CFBundleShortVersionString"]
            m = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", ver)
            found.append(tuple(int(g or 0) for g in m.groups()))
        except (OSError, KeyError, AttributeError, plistlib.InvalidFileException):
            continue
    return max(found, default=None)


def num(x):
    """A number the way Live writes it: no trailing zeros, no exponent."""
    t = ("%.12f" % float(x)).rstrip("0").rstrip(".")
    return "0" if t in ("", "-0") else t


def crc16(data):
    """CRC-16/UMTS (poly 0x8005, init 0, no reflection) of `data`."""
    crc = 0
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x8005) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def live_crc(path):
    """The OriginalCrc Live stores for a sample: crc16 of its first 16 KiB."""
    with open(path, "rb") as f:
        return crc16(f.read(16384))


def attr(s):
    return escape(str(s), {'"': "&quot;"})


# --- warp map and geometry ---------------------------------------------------

def warp_markers(period, warp_map):
    """[(sec, beat)] for a clip. No drift: the two-marker map Live writes on
    import, which pins the clip to the set tempo. Drift: the measured map, with
    a leading (0, 0) added if it does not start there."""
    if not warp_map or len(warp_map) < 2:
        return [(0.0, 0.0), (period / 32.0, 1.0 / 32.0)]
    out = [(float(sec), float(beat)) for beat, sec in warp_map]
    if out[0][0] > 0:
        out.insert(0, (0.0, 0.0))
    return out


def sample_beats(seconds, period, warp_map):
    """Beat time of `seconds` into the sample, through the warp map if any."""
    from stems2live import sample_time_to_beats
    return sample_time_to_beats(seconds, warp_map, period)


def audio_info(path):
    """(frames, sample_rate) of an audio file."""
    try:
        import soundfile as sf
        i = sf.info(path)
        return int(i.frames), int(i.samplerate)
    except (ImportError, RuntimeError):      # no soundfile, or a format it cannot read (m4a)
        import subprocess
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
             "stream=sample_rate,duration", "-of", "csv=p=0", path],
            capture_output=True, text=True, check=True).stdout.strip().split(",")
        rate = int(out[0])
        return int(round(float(out[1]) * rate)), rate


def make_clip(name, path, relpath, start, trim_beats, period, warp_map, colour,
              disabled=False, clip_id=0, info=None, new_schema=False):
    """One arrangement AudioClip element for `path`, placed at beat `start`.
    `new_schema` adds the two elements Live 12.4 writes (see CLIP_WRAPPER_XML)."""
    frames, rate = info or audio_info(path)
    total = sample_beats(frames / float(rate), period, warp_map)
    length = total - trim_beats
    markers = "\n".join(
        '<WarpMarker Id="%d" SecTime="%s" BeatTime="%s" />'
        % (2 + i, num(sec), num(beat))
        for i, (sec, beat) in enumerate(warp_markers(period, warp_map)))
    xml = CLIP.substitute(
        clip_id=clip_id, start=num(start), end=num(start + length),
        trim=num(trim_beats), total=num(total), name=attr(name),
        colour=colour, disabled="true" if disabled else "false",
        relpath=attr(relpath), path=attr(path), size=os.path.getsize(path), crc=live_crc(path),
        mtime=int(os.path.getmtime(path)), frames=frames, rate=rate,
        markers=markers,
        wrapper=CLIP_WRAPPER_XML if new_schema else "",
        hint=CLIP_HINT_XML if new_schema else "")
    return ET.fromstring(xml)


# --- the set -----------------------------------------------------------------

def read_set(path):
    with gzip.open(path, "rb") as f:
        return ET.fromstring(f.read())


def _max_id(root, tags):
    return max([int(e.get("Id")) for t in tags for e in root.iter(t)
                if e.get("Id", "").lstrip("-").isdigit()] or [0])


def _is_pointee(el):
    return "Id" in el.attrib and (el.tag.endswith("Target") or el.tag == "Pointee")


def clone_track(proto, track_id, ids, name, colour, gain, clips, muted=False):
    """A copy of `proto` renamed `name`, with fresh pointee ids from `ids` (an
    iterator), `gain` (linear) on its fader, and `clips` as its arrangement.
    `muted` turns the track's activator (Speaker) off."""
    t = copy.deepcopy(proto)
    t.set("Id", str(track_id))
    for el in t.iter():
        if _is_pointee(el):
            el.set("Id", str(next(ids)))
    nm = t.find("Name")
    nm.find("EffectiveName").set("Value", name)
    nm.find("UserName").set("Value", name)
    nm.find("MemorizedFirstClipName").set("Value", name)
    t.find("Color").set("Value", str(colour))
    t.find("DeviceChain/Mixer/Volume/Manual").set("Value", num(gain))
    if muted:
        t.find("DeviceChain/Mixer/Speaker/Manual").set("Value", "false")
    events = t.find("DeviceChain/MainSequencer/Sample/ArrangerAutomation/Events")
    for c in list(events):
        events.remove(c)
    for c in clips:
        events.append(c)
    return t


def set_tempo(root, bpm):
    """Set the song tempo in both places Live keeps it: the fader's manual value
    and the tempo automation lane's starting event. Live plays the automation
    lane, so setting only the manual value leaves the song at the template's 120."""
    bpm = num(round(bpm, 3))
    main = root.find("LiveSet/MainTrack")
    tempo = main.find("DeviceChain/Mixer/Tempo")
    tempo.find("Manual").set("Value", bpm)
    target = tempo.find("AutomationTarget").get("Id")
    for env in main.iter("AutomationEnvelope"):
        if env.find("EnvelopeTarget/PointeeId").get("Value") == target:
            for ev in env.iter("FloatEvent"):
                ev.set("Value", bpm)


def set_locators(root, locators):
    """Replace the set's locators with [{time, name}]."""
    outer = root.find("LiveSet/Locators")
    inner = outer.find("Locators")
    for c in list(inner):
        inner.remove(c)
    for i, loc in enumerate(locators):
        e = ET.SubElement(inner, "Locator", Id=str(i))
        for tag, val in (("LomId", "0"), ("Time", num(loc["time"])),
                         ("Name", loc["name"]), ("Annotation", ""),
                         ("IsSongStart", "false")):
            ET.SubElement(e, tag, Value=val)


def build_set(root, stems, start_beat, trim_sec, period, warp_map, bpm,
              headroom_db=6.0, locators=None, rel_dir=None, mute=(),
              energy=None, main_energy=None, rack=None, ref=None):
    """Edit `root` (a parsed template) in place. `stems` is the ordered
    [(name, absolute_path)]. `energy` {name: [(beat, value)]} and `main_energy`
    [(beat, value)] add energy lanes (see the module docstring). `ref`
    (absolute_path, path relative to the .als) adds the original mix as a muted
    REF track after the stems. Returns the list of track names written."""
    tracks_el = root.find("LiveSet/Tracks")
    audio = [t for t in tracks_el if t.tag == "AudioTrack"]
    if not audio:
        raise ValueError("the template has no AudioTrack to copy")
    proto, slot = audio[0], list(tracks_el).index(audio[0])
    for t in audio:
        tracks_el.remove(t)

    pointee = root.find("LiveSet/NextPointeeId")
    ids = iter(range(max(int(pointee.get("Value")), _max_id(root, ["Pointee"]) + 1),
                     10 ** 9))
    next_track = _max_id(root, TRACK_TAGS) + 1
    gain = 10 ** (-abs(headroom_db) / 20.0)
    trim_beats = sample_beats(trim_sec, period, warp_map)
    version = set_live_version(root)
    new_schema = version is not None and version[:2] >= NEW_CLIP_SCHEMA

    for i, (name, path) in enumerate(stems):
        rel = os.path.join(rel_dir, os.path.basename(path)) if rel_dir \
            else os.path.basename(path)
        clip = make_clip(name, path, rel, start_beat, trim_beats, period,
                         warp_map, COLOURS.get(name, 0), disabled=name in mute,
                         new_schema=new_schema)
        track = clone_track(proto, next_track + i, ids, name, COLOURS.get(name, 0),
                            gain, [clip])
        if energy and name in energy:
            rack = rack if rack is not None else read_rack()
            add_energy_lane(track, ids, energy[name], rack)
        tracks_el.insert(slot + i, track)
    if main_energy:
        rack = rack if rack is not None else read_rack()
        add_energy_lane(root.find("LiveSet/MainTrack"), ids, main_energy, rack)
    if energy or main_energy:
        # Open in automation mode (the A key), so every lane shows straight away.
        _child(root, "LiveSet/AutomationMode").set("Value", "true")

    names = [n for n, _ in stems]
    if ref:
        # After the energy lanes, so the stems' and Main's ids are the same with or without it.
        path, rel = ref
        clip = make_clip(REF_NAME, path, rel, start_beat, trim_beats, period,
                         warp_map, REF_COLOUR, new_schema=new_schema)
        tracks_el.insert(slot + len(stems), clone_track(
            proto, next_track + len(stems), ids, REF_NAME, REF_COLOUR, gain,
            [clip], muted=True))
        names.append(REF_NAME)

    pointee.set("Value", str(next(ids)))
    set_tempo(root, bpm)
    if locators is not None:
        set_locators(root, locators)
    return names


# --- energy lanes ------------------------------------------------------------

def bar_power(path, beat_of, first_beat=0.0, hop=ENERGY_HOP):
    """Mean power (mean square, channels averaged) of `path` per arrangement bar.

    `beat_of(sec)` maps a time in the file to an arrangement beat; readings
    before `first_beat` (the trimmed lead-in, which never plays) are dropped.
    Returns {bar_index: power}, bar 0 starting at beat 0."""
    import numpy as np
    import soundfile as sf
    rate = sf.info(path).samplerate
    sums, counts, pos = {}, {}, 0
    for block in sf.blocks(path, blocksize=hop, dtype="float32", always_2d=True):
        beat = beat_of((pos + len(block) / 2.0) / rate)
        pos += len(block)
        if beat < first_beat:
            continue
        bar = int(math.floor(beat / BEATS_PER_BAR))
        sums[bar] = sums.get(bar, 0.0) + float(np.mean(np.square(block, dtype=np.float64)))
        counts[bar] = counts.get(bar, 0) + 1
    return {b: sums[b] / counts[b] for b in sums}


def peak_db(*powers):
    """dB of the loudest bar across one or more bar_power results."""
    top = max([p for pw in powers for p in pw.values()] or [0.0])
    return 10 * math.log10(top) if top > 0 else 0.0


def energy_points(power, ref_db, range_db=ENERGY_RANGE_DB):
    """[(beat, 0..127)] at each bar start: dB against `ref_db`, `range_db` deep."""
    out = []
    for bar in sorted(power):
        db = 10 * math.log10(power[bar]) if power[bar] > 0 else -1e9
        level = min(1.0, max(0.0, (db - ref_db + range_db) / range_db))
        out.append((float(bar * BEATS_PER_BAR), round(127.0 * level, 2)))
    return out


def _child(parent, path):
    """parent.find(path), creating each missing element on the way."""
    for tag in path.split("/"):
        nxt = parent.find(tag)
        parent = nxt if nxt is not None else ET.SubElement(parent, tag)
    return parent


def add_energy_lane(track, ids, points, rack_proto):
    """Put a copy of `rack_proto` first on `track`'s devices and automate its
    Macro 1 with `points` [(beat, value)]. Pointee ids come from `ids`."""
    rack = copy.deepcopy(rack_proto)
    for el in rack.iter():
        if _is_pointee(el):
            el.set("Id", str(next(ids)))
    devices = _child(track, "DeviceChain/DeviceChain/Devices")
    rack.set("Id", str(max([int(d.get("Id", 0)) for d in devices] or [-1]) + 1))
    devices.insert(0, rack)
    first = points[0][1] if points else 0.0
    rack.find("MacroControls.0/Manual").set("Value", num(first))

    envs = _child(track, "AutomationEnvelopes/Envelopes")
    env = ET.SubElement(envs, "AutomationEnvelope", Id=str(len(envs)))
    ET.SubElement(ET.SubElement(env, "EnvelopeTarget"), "PointeeId",
                  Value=rack.find("MacroControls.0/AutomationTarget").get("Id"))
    auto = ET.SubElement(env, "Automation")
    events = ET.SubElement(auto, "Events")
    ET.SubElement(events, "FloatEvent", Id="0", Time=PRE_ROLL, Value=num(first))
    for i, (beat, value) in enumerate(points, 1):
        ET.SubElement(events, "FloatEvent", Id=str(i), Time=num(beat), Value=num(value))
    view = ET.SubElement(auto, "AutomationTransformViewState")
    ET.SubElement(view, "IsTransformPending", Value="false")
    ET.SubElement(view, "TimeAndValueTransforms")
    show_lane(track, LANE_FIRST_DEVICE, LANE_MACRO_1)
    return rack


def show_lane(track, device, parameter):
    """Make `track`'s first automation lane the one for `device`/`parameter`
    (Live's lane indices, see LANE_FIRST_DEVICE), so it is what the track shows
    when the set opens in automation mode."""
    lanes = _child(track, "DeviceChain/AutomationLanes/AutomationLanes")
    lane = lanes.find("AutomationLane")
    if lane is None:
        lane = ET.SubElement(lanes, "AutomationLane", Id="0")
        for tag, val in (("SelectedDevice", "0"), ("SelectedEnvelope", "0"),
                         ("IsContentSelectedInDocument", "false"), ("LaneHeight", "68")):
            ET.SubElement(lane, tag, Value=val)
    _child(lane, "SelectedDevice").set("Value", str(device))
    _child(lane, "SelectedEnvelope").set("Value", str(parameter))


def read_rack(path=ENERGY_RACK):
    return ET.parse(path).getroot()


def write_set(root, out):
    ET.indent(root, space="\t")
    data = ('<?xml version="1.0" encoding="UTF-8"?>\n'.encode()
            + ET.tostring(root, encoding="utf-8", short_empty_elements=True) + b"\n")
    with gzip.GzipFile(out, "wb", mtime=0) as f:
        f.write(data)


# --- command line ------------------------------------------------------------

def default_out(stems_dir):
    stems_dir = os.path.abspath(stems_dir).rstrip("/")
    base = re.sub(r"_stems$", "", os.path.basename(stems_dir))
    return os.path.join(os.path.dirname(stems_dir), base + ".als")


def find_ref(stems_dir):
    """The original mix beside `stems_dir` (its name without _stems, plus an
    audio extension), or None."""
    stems_dir = os.path.abspath(stems_dir).rstrip("/")
    base = os.path.join(os.path.dirname(stems_dir),
                        re.sub(r"_stems$", "", os.path.basename(stems_dir)))
    return next((base + e for e in REF_EXTS if os.path.isfile(base + e)), None)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Write a Live project from a stems folder, without Live")
    ap.add_argument("stems_dir")
    ap.add_argument("-o", "--out", help="output .als (default: next to the "
                    "stems folder, named after it)")
    ap.add_argument("--template", default=DEFAULT_TEMPLATE,
                    help="empty Live set to copy (default: %(default)s). The Set is written "
                         "for the Live version that saved it: if a newer Live is "
                         "installed, open the template in Live and save it once")
    ap.add_argument("--tempo", type=float, default=None,
                    help="override the measured tempo")
    ap.add_argument("--no-tempo-check", action="store_true",
                    help="keep the beat detector's tempo without asking the kick "
                         "stem whether it is right")
    ap.add_argument("--no-kick-grid", action="store_true",
                    help="keep the beat detector's grid instead of refitting it to "
                         "the kick attacks (and keep any warp map it wrote)")
    ap.add_argument("--start-bar", type=int, default=9,
                    help="bar the clips start on (default 9)")
    ap.add_argument("--headroom", type=float, default=6.0,
                    help="dB to pull every stem track down by (default 6)")
    ap.add_argument("--no-align", action="store_true",
                    help="place clips at the raw file start")
    ap.add_argument("--no-locators", action="store_true",
                    help="skip section detection")
    ap.add_argument("--no-energy", action="store_true",
                    help="skip the per-stem energy automation lanes")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--ref", metavar="FILE", help="the original mix to add as a muted "
                   "REF track (default: the file beside the stems folder named like it)")
    g.add_argument("--no-ref", action="store_true", help="leave the REF track out")
    ap.add_argument("-f", "--force", action="store_true",
                    help="overwrite the output if it exists")
    args = ap.parse_args(argv)

    stems_dir = os.path.abspath(args.stems_dir)
    out = os.path.abspath(args.out) if args.out else default_out(stems_dir)
    if not os.path.isdir(stems_dir):
        sys.exit("no such stems folder: %s" % args.stems_dir)
    if not os.path.isfile(args.template):
        sys.exit("template not found: %s (see --template)" % args.template)
    if os.path.exists(out) and not args.force:
        sys.exit("%s exists; --force to overwrite" % out)

    ref_file = None
    if args.ref:
        if not os.path.isfile(args.ref):
            sys.exit("no such --ref file: %s" % args.ref)
        ref_file = os.path.abspath(args.ref)
    elif not args.no_ref:
        ref_file = find_ref(stems_dir)

    paths = {}
    for f in sorted(os.listdir(stems_dir)):
        if f.endswith((".flac", ".wav")):
            paths.setdefault(os.path.splitext(f)[0], os.path.join(stems_dir, f))
    if not paths:
        sys.exit("no .wav/.flac files in %s" % stems_dir)

    from beat_aligner import analyze_alignment
    from stems2live import (arrange_stems, bar_aligned_placement, centroid,
                            section_grid)
    grid = analyze_alignment(stems_dir, override_tempo=args.tempo,
                             tempo_check=not args.no_tempo_check,
                             kick_grid=not args.no_kick_grid)
    bpm = args.tempo or grid["bpm"]
    period = float(grid["period"])
    warp_map = grid.get("warp_map") or []

    start, trim = 0.0, 0.0
    if not args.no_align:
        start, trim, _ = bar_aligned_placement(grid, args.start_bar, bpm)

    cent = {n: centroid(p) for n, p in paths.items()}
    order = arrange_stems(sorted(paths), cent)
    mute = ({"drums"} if "drums" in order
            and any(n.startswith("drums_") for n in order) else set())

    locators = None
    if not args.no_locators:
        from sections import detect_sections, sections_to_locators
        secs = detect_sections(stems_dir, **section_grid(grid, args.no_align))
        locators = [dict(l, time=max(0.0, l["time"]))
                    for l in sections_to_locators(secs, period, start - trim / period)]

    energy = main_energy = None
    if not args.no_energy:
        trim_beats = sample_beats(trim, period, warp_map)
        beat_of = lambda sec: start + sample_beats(sec, period, warp_map) - trim_beats
        power = {n: bar_power(paths[n], beat_of, start) for n in order}
        audible = [power[n] for n in order if n not in mute]
        ref = peak_db(*audible)
        energy = {n: energy_points(power[n], ref) for n in order}
        total = {}
        for pw in audible:
            for bar, p in pw.items():
                total[bar] = total.get(bar, 0.0) + p
        main_energy = energy_points(total, peak_db(total), MAIN_RANGE_DB)

    root = read_set(args.template)
    tmpl_ver, live_ver = set_live_version(root), installed_live_version()
    if tmpl_ver and live_ver and live_ver > tmpl_ver:
        print("note: the template was saved by Live %s, the installed Live is %s; "
              "the Set is written for %s. Open the template in Live and save it "
              "once to update it." % (".".join(map(str, tmpl_ver)),
                                      ".".join(map(str, live_ver)),
                                      ".".join(map(str, tmpl_ver))), file=sys.stderr)
    rel_dir = os.path.relpath(stems_dir, os.path.dirname(out))
    ref_arg = None
    if ref_file:
        ref_arg = (ref_file, os.path.relpath(ref_file, os.path.dirname(out)))
        frames, rate = audio_info(ref_file)
        sframes, srate = audio_info(paths[order[0]])
        if abs(frames / float(rate) - sframes / float(srate)) > REF_LENGTH_TOL:
            print("warning: %s is %.3f s long, the stems %.3f s; REF added anyway"
                  % (os.path.basename(ref_file), frames / float(rate), sframes / float(srate)))
    build_set(root, [(n, paths[n]) for n in order], start, trim, period, warp_map,
              bpm, args.headroom, locators, rel_dir, mute, energy, main_energy,
              ref=ref_arg)
    write_set(root, out)
    if os.path.dirname(out) == os.path.dirname(stems_dir):
        # The track folder (WAV, stems, .als) becomes the Live project, so ⌘S
        # saves this set where it is instead of nesting a new project folder.
        os.makedirs(os.path.join(os.path.dirname(out), PROJECT_INFO), exist_ok=True)

    print("wrote %s" % out)
    print("  %d tracks, %.3f BPM, clips at bar %.2f, %s locators"
          % (len(order), bpm, start / 4.0 + 1.0,
             "no" if locators is None else len(locators)))
    if ref_arg:
        print("  REF: %s, muted track, last" % os.path.basename(ref_file))
    elif not args.no_ref:
        print("  no original mix beside the stems folder: no REF track (--ref FILE)")
    if mute:
        print("  'drums' clip is muted: the drum parts sum back to it")
    if energy:
        print("  energy lanes: Macro 1 of an 'Energy' rack on every stem and on Main, "
              "one point per bar, shown when the set opens")


if __name__ == "__main__":
    main()
