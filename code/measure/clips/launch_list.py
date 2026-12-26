"""When every one of the 89 launches starts, and how it ended. Read by eye from the four launch clips.

Not a script of its own. The names "A-D-1", "A-E-2", "B-D-3" and "B-E-4" are the clips 1 to 4: track, cells, number.
"|" separates the launches of car C1 from those of car C2.

The seconds are those of the video, which runs five times slower than the real thing: divide by 5 for real seconds.
A launch starts when the car enters the right side of the big loop. The letters are explained in docs/PROTOCOL.md.
"""

LAUNCH_SECONDS = {
    "A-D-1": "50.7 78.5 101.1 122.9 143.3 172.1 218.4 256.7 288.2 316.1 "
    "| 374.0 402.3 431.6 455.8 483.7 505.4 529.7 562.8 590.8 629.2 651.5",
    "A-E-2": "43.9 65.8 87.5 129.3 151.0 171.0 192.9 230.1 259.6 289.5 "
    "| 359.4 383.1 406.6 427.3 447.3 467.4 487.7 513.0 533.6 554.4 576.3",
    "B-D-3": "50.3 70.6 91.6 112.8 133.0 160.2 187.3 214.6 236.7 259.3 280.9 "
    "| 342.1 358.2 375.2 408.7 425.2 446.1 461.2 478.1 504.7 527.1 546.6",
    "B-E-4": "46.0 64.0 86.6 103.3 125.1 148.0 169.8 191.9 223.5 245.3 267.0 304.8 "
    "| 379.6 395.2 411.3 426.3 441.6 459.5 475.7 497.8 512.3 527.6 543.8 559.9 575.6",
}
SCORES = {
    "A-D-1": "MMMMMMMMMM MBBBBBMBMBM",
    "A-E-2": "MMMMMMMMMM BBBBBBBBBBB",
    "B-D-3": "MBBMMBBBBMM RRXRYRRYRR-",
    "B-E-4": "RBRBBBBXBBXY RRRRRRYRRRRR-",
}
