"""Printable tags (DICT_4X4_50), one per A4 page, at exact size. Writes ../relay_tags.pdf. Print at 100 % scale."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DPI = 300
TAGS = [  # id, side of the black square (mm), role.  1x robots, 2x places, 3x obstacles, 4x camera references
    (11, 90, "PINK CAR, on top (arrow = car's front)"),
    (12, 90, "LEKIWI, flat on its top plate"),
    (21, 120, "CAR MEETING POINT (where the car drives to)"),
    (22, 120, "BOX, standing behind it (driving camera)"),
    (23, 60, "INSIDE THE BOX, flat (wrist camera)"),
    (24, 120, "LEKIWI PARKING SPOT"),
    (31, 120, "OBSTACLE"),
    (32, 120, "OBSTACLE"),
    (33, 120, "OBSTACLE"),
    (41, 150, "REFERENCE, flat, in view of camera 1 (arrow up = same way as tag 42)"),
    (42, 150, "REFERENCE, flat, in view of camera 2 (arrow up = same way as tag 41)"),
    (25, 120, "CAR STATION (where the car waits for the next cube)"),
]


def px(mm):
    return round(mm / 25.4 * DPI)


dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
font = ImageFont.truetype("arial.ttf", px(7))
small = ImageFont.truetype("arial.ttf", px(4.5))
pages = []
for tag_id, side, role in TAGS:
    page = Image.new("L", (px(210), px(297)), 255)
    marker = Image.fromarray(cv2.aruco.generateImageMarker(dictionary, tag_id, px(side)))
    x, y = (page.width - marker.width) // 2, px(55)
    page.paste(marker, (x, y))
    draw = ImageDraw.Draw(page)
    draw.text((page.width // 2, px(22)), f"ID {tag_id}   TOP", font=font, anchor="mm", fill=0)
    draw.text((page.width // 2, y + marker.height + px(25)), role, font=small, anchor="mm", fill=0)
    draw.text((page.width // 2, y + marker.height + px(34)),
              f"black square must measure {side} mm - print at 100 % / actual size", font=small, anchor="mm", fill=0)
    draw.line([(x, px(280)), (x + px(100), px(280))], fill=0, width=4)
    draw.text((x, px(285)), "this line is 100 mm", font=small, anchor="lm", fill=0)
    found = cv2.aruco.ArucoDetector(dictionary).detectMarkers(np.array(page))[1]
    assert found is not None and found.flatten().tolist() == [tag_id], tag_id
    pages.append(page)
pages[0].save("../relay_tags.pdf", save_all=True, append_images=pages[1:], resolution=DPI)
print(len(pages), "pages written to ../relay_tags.pdf, all detected correctly")
