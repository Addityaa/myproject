import string
import easyocr

# Initialize the OCR reader
reader = easyocr.Reader(['en'], gpu=False)

# Mapping dictionaries for character conversion
dict_char_to_int = {'O': '0', 'I': '1', 'J': '3', 'A': '4', 'G': '6', 'S': '5'}
dict_int_to_char = {'0': 'O', '1': 'I', '3': 'J', '4': 'A', '6': 'G', '5': 'S'}

def write_csv(results, output_path):
    """Writes detection results to a CSV file."""
    with open(output_path, 'w', newline='') as f:
        f.write('frame_number,car_id,car_bbox,license_plate_bbox,license_plate_bbox_score,license_number,license_number_score\n')

        for frame_number in results.keys():
            for car_id in results[frame_number].keys():
                if 'car' in results[frame_number][car_id] and \
                   'license_plate' in results[frame_number][car_id] and \
                   'text' in results[frame_number][car_id]['license_plate']:

                    car_bbox = results[frame_number][car_id]['car']['bbox']
                    lp_bbox = results[frame_number][car_id]['license_plate']['bbox']
                    lp_score = results[frame_number][car_id]['license_plate']['bbox_score']
                    lp_text = results[frame_number][car_id]['license_plate']['text']
                    lp_text_score = results[frame_number][car_id]['license_plate']['text_score']

                    f.write(f"{frame_number},{car_id},[{car_bbox[0]} {car_bbox[1]} {car_bbox[2]} {car_bbox[3]}],"
                            f"[{lp_bbox[0]} {lp_bbox[1]} {lp_bbox[2]} {lp_bbox[3]}],{lp_score},{lp_text},{lp_text_score}\n")


def license_complies_format(text):
    """Checks if the license plate text follows the correct format."""
    if len(text) != 7:
        return False

    if (
        (text[0] in string.ascii_uppercase or text[0] in dict_int_to_char) and
        (text[1] in string.ascii_uppercase or text[1] in dict_int_to_char) and
        (text[2].isdigit() or text[2] in dict_char_to_int) and
        (text[3].isdigit() or text[3] in dict_char_to_int) and
        (text[4] in string.ascii_uppercase or text[4] in dict_int_to_char) and
        (text[5] in string.ascii_uppercase or text[5] in dict_int_to_char) and
        (text[6] in string.ascii_uppercase or text[6] in dict_int_to_char)
    ):
        return True
    return False

def format_license(text):
    """Formats the license plate text by correcting misread characters."""
    formatted_text = ""
    mapping = {0: dict_int_to_char, 1: dict_int_to_char, 4: dict_int_to_char, 5: dict_int_to_char, 6: dict_int_to_char,
               2: dict_char_to_int, 3: dict_char_to_int}
    
    for i, char in enumerate(text):
        formatted_text += mapping[i].get(char, char)

    return formatted_text


def read_license_plate(license_plate_crop):
    """Reads the license plate text from the cropped image."""
    detections = reader.readtext(license_plate_crop)

    for bbox, text, score in detections:
        text = text.upper().replace(' ', '')

        if license_complies_format(text):
            return format_license(text), score

    return None, None  # If no valid license plate is found


def get_car(license_plate, vehicle_track_ids):
    """Finds the vehicle that matches the given license plate."""
    x1, y1, x2, y2, score, class_id = license_plate

    for xcar1, ycar1, xcar2, ycar2, car_id in vehicle_track_ids:
        if x1 > xcar1 and y1 > ycar1 and x2 < xcar2 and y2 < ycar2:
            return xcar1, ycar1, xcar2, ycar2, car_id

    return -1, -1, -1, -1, -1  # No car found
