import requests
from bs4 import BeautifulSoup
import os
import urllib.request
import easyocr
import cv2
import numpy as np
import pandas as pd

def get_station_images(url):
    response = requests.get(url)
    response.encoding = 'utf-8'
    soup = BeautifulSoup(response.text, 'html.parser')

    data = []

    for img in soup.find_all('img'):
        src = img.get('src', '')

        # Determine if this image is a timetable image by looking at its parent containers
        li = img.find_parent('li')
        if not li:
            continue

        station_div = li.find_previous('div', class_='states-tit')
        day_type_div = li.find_previous('div', class_='statest')

        # Additional check to ensure it's actually within a train time list context
        if not station_div or not day_type_div:
            continue

        # Ensure it's likely a schedule image
        if 'file' not in src and 'http' not in src:
            continue

        if not src.startswith('http'):
            src = 'https://www.bjmoa.cn' + src

        station_text = station_div.text.strip() if station_div else 'Unknown'
        station = station_text.replace('工作日', '').replace('双休日', '').replace('站', '')

        day_type_text = day_type_div.text.strip() if day_type_div else 'Unknown'
        if '工作日' in day_type_text:
            day_type = '工作日'
        elif '双休日' in day_type_text:
            day_type = '双休日'
        else:
            day_type = 'Unknown'

        data.append({
            'station': station,
            'day_type': day_type,
            'url': src
        })
    return data

def extract_timetable_from_image(url, reader):
    try:
        req = urllib.request.urlopen(url)
        arr = np.asarray(bytearray(req.read()), dtype=np.uint8)
        img = cv2.imdecode(arr, -1)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        result = reader.readtext(gray)

        hours = []
        minutes = []
        direction = ""

        for bbox, text, prob in result:
            if "方向" in text:
                direction = text.strip()
                continue

            clean_text = "".join(filter(str.isdigit, text))
            if not clean_text:
                continue

            x_min = bbox[0][0]
            y_min = bbox[0][1]

            val = int(clean_text)
            if len(clean_text) <= 2:
                minutes.append({'y': y_min, 'x': x_min, 'val': val})

        rows = []
        minutes.sort(key=lambda item: item['y'])

        if not minutes:
            return [], direction

        current_row = [minutes[0]]
        for item in minutes[1:]:
            if abs(item['y'] - current_row[0]['y']) < 20:
                current_row.append(item)
            else:
                rows.append(current_row)
                current_row = [item]
        rows.append(current_row)

        timetable = []
        for row in rows:
            row.sort(key=lambda item: item['x'])
            hour_item = row[0]
            hour = hour_item['val']

            if 4 <= hour <= 24:
                for min_item in row[1:]:
                    minute = min_item['val']
                    if 0 <= minute < 60:
                        timetable.append(f"{hour:02d}:{minute:02d}")

        return timetable, direction
    except Exception as e:
        print(f"Error processing {url}: {e}")
        return [], ""

def build_journeys(timetable_data):
    groups = {}
    for entry in timetable_data:
        key = (entry['day_type'], entry['direction'])
        if key not in groups:
            groups[key] = []
        groups[key].append(entry)

    all_trains = []

    for key, stations_data in groups.items():
        day_type, direction = key

        if "新宫" in direction:
            stations_data = list(reversed(stations_data))

        def to_minutes(t_str):
            h, m = map(int, t_str.split(':'))
            if h < 4:
                h += 24
            return h * 60 + m

        for s_idx, s_data in enumerate(stations_data):
            s_data['parsed_times'] = sorted(list(set([to_minutes(t) for t in s_data['times']])))
            s_data['used'] = [False] * len(s_data['parsed_times'])

        for s_idx in range(len(stations_data)):
            for t_idx, t_min in enumerate(stations_data[s_idx]['parsed_times']):
                if stations_data[s_idx]['used'][t_idx]:
                    continue

                train = {'day_type': day_type, 'direction': direction}
                train[stations_data[s_idx]['station']] = f"{t_min//60%24:02d}:{t_min%60:02d}"
                stations_data[s_idx]['used'][t_idx] = True

                current_time = t_min
                for next_s_idx in range(s_idx + 1, len(stations_data)):
                    best_match_idx = -1
                    for n_t_idx, n_t_min in enumerate(stations_data[next_s_idx]['parsed_times']):
                        if not stations_data[next_s_idx]['used'][n_t_idx]:
                            if 0 < (n_t_min - current_time) <= 15:
                                best_match_idx = n_t_idx
                                break
                    if best_match_idx != -1:
                        stations_data[next_s_idx]['used'][best_match_idx] = True
                        current_time = stations_data[next_s_idx]['parsed_times'][best_match_idx]
                        time_str = f"{current_time//60%24:02d}:{current_time%60:02d}"
                        train[stations_data[next_s_idx]['station']] = time_str

                all_trains.append(train)

    return all_trains

if __name__ == '__main__':
    url = 'https://www.bjmoa.cn/trainTimeList_363.html?sline=16'
    images = get_station_images(url)

    reader = easyocr.Reader(['ch_sim', 'en'], gpu=False)

    timetable_data = []

    for idx, img in enumerate(images):
        print(f"Processing {idx+1}/{len(images)}: {img['station']} {img['day_type']}")
        times, direction = extract_timetable_from_image(img['url'], reader)
        if times and direction:
            timetable_data.append({
                'station': img['station'],
                'day_type': img['day_type'],
                'direction': direction,
                'times': times
            })

    trains = build_journeys(timetable_data)

    if trains:
        df = pd.DataFrame(trains)

        station_names_ordered = []
        for img in images:
            if img['station'] not in station_names_ordered:
                station_names_ordered.append(img['station'])

        cols = ['day_type', 'direction'] + [col for col in station_names_ordered if col in df.columns]
        df = df[cols]

        df.to_csv('train_timetable.csv', index=False, encoding='utf-8-sig')
        print("Saved to train_timetable.csv")
    else:
        print("No trains parsed.")
