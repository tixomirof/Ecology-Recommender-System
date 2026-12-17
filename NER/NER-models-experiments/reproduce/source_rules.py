"""Frozen v2 span filters for the evaluated scientific texts."""

import re

from annotation_evaluator import normalize_text

CATEGORIES = ("METHOD", "OBJECT", "DATA", "METRIC")

LETTER = re.compile(r"[^\W\d_]", re.U)

META = re.compile(r"(?i)https?\s*:\s*//\S+|(?:www\.)\S+|\[email\s+protected\]|[\w.+-]+\s*@\s*[\w.-]+|\b(?:doi\s*:\s*|doi\.org/)10\.\d{4,9}/\S+")

REJECT_TERMS = re.compile(r"(?i)\b(?:e-?mail|https?|copyright|keywords?|abstract|references|литература|библиографический список|университет\w*|академик\w*|кафедр\w*|издательств\w*|научный сотрудник|ключевые слова|рисунок|таблица|введение|заключение)\b")

INITIALS = re.compile(r"\b[А-ЯЁA-Z]\.\s*[А-ЯЁA-Z]\.")

WORD = re.compile(r"[^\W_]+(?:[-‐‑][^\W_]+)*", re.U)

EDGE_WORDS = {'и','а','или','но','также','который','которая','которые','которых','соответственно','рис','табл'}

TRAIL_WORDS = EDGE_WORDS | {'в','во','из','с','со','за','на','от','под','над','и','к','для','при','по'}

def eligible_phrase(text, start, end, category):
    if not (0 <= start < end <= len(text)) or category not in {'METHOD','OBJECT','DATA','METRIC'}:
        return False
    phrase = text[start:end]
    if phrase != phrase.strip() or not LETTER.search(phrase):
        return False
    if len(phrase) == 1:
        # Standalone table codes and defined variable names can be legitimate.
        return (category in {'OBJECT','METRIC'} and phrase.isupper()
                and (start == 0 or not text[start-1].isalnum())
                and (end == len(text) or not text[end].isalnum())
                and bool(re.match(r"\s*[=–—]\s*\w",text[end:end+20])))
    if start and text[start-1].isalnum() and phrase[0].isalnum():
        return False
    if end < len(text) and text[end].isalnum() and phrase[-1].isalnum():
        return False
    if META.search(phrase) or INITIALS.search(phrase) or REJECT_TERMS.search(phrase):
        return False
    if re.search(r"[#@|■□►]|\[\s*\d|[=]{2,}|[\t\r\n]{2,}",phrase):
        return False
    tokens = WORD.findall(phrase.casefold())
    if not tokens or tokens[0] in EDGE_WORDS or tokens[-1] in TRAIL_WORDS:
        return False
    if not any(len(t) >= 2 and LETTER.search(t) for t in tokens):
        return False
    if category=='METRIC' and re.fullmatch(r"(?i)(?:\d+[.,]?\d*\s*)?(?:мг|кг|г|т|км|м|см|мм|га|град|квт|вт|сут|лет|год|тыс|млн|г/м2)\.?",phrase):
        return False
    return True

UNIT = re.compile(
    r"(?i)(?:[-+−]?\d+(?:[.,]\d+)?\s*)?(?:pp[mb](?:v)?|мкг|мг|кг|мкм|мм|см|км|га|"
    r"г|т|м|с|сут|час|кпа|мпа|па|гпа|мвт|квт|вт|кдж|мдж|дж|°\s*[cс]|кмоль|моль|%)"
    r"(?:\s*[/·•]\s*(?:м[23²³]?|км[23²³]?|га|год|сут|с|ч|кг|л|моль))*\.?")

FOREIGN_CODE = re.compile(r'(?=[A-Za-z0-9().-]*[A-Za-z])[A-Za-z0-9().-]{1,15}')

PLOT_MARK = re.compile(r'[.·_─—-]{5,}|(?:[■□©®#]\s*){2,}|(?:\b[^\W\d_]\b[^\w]{1,5}){6,}')

CYR_WORD = re.compile(r'[А-Яа-яЁё]{4,}')

ENGLISH_CONTEXT = re.compile(r'\b(?:of|the|in|on|by|with|and|for|from|is)\b',re.I)

def integrity_span(text,start,end,cat,left,right):
    """Return (start, end, reason); start=None means structurally unusable."""
    term=text[start:end]
    if ((start>=left+2 and term[0].isdigit() and text[start-1] in ',.' and text[start-2].isdigit())
            or (end+1<right and term[-1].isdigit() and text[end] in ',.' and text[end+1].isdigit())):
        return None,None,'часть десятичной записи'
    if cat=='METRIC' and UNIT.fullmatch(term):
        return None,None,'единица без названия показателя'
    if term.casefold() in {'url','isbn','issn','doi'}:
        return None,None,'маркер выходных сведений'

    tokens=term.split()
    if (len(tokens)>2 and re.fullmatch(r'[a-zA-Z0-9\s]+',term)
            and sum(len(t)==1 and t.isalpha() for t in tokens)>=2
            and any(re.fullmatch(r'\d+[A-Za-z]{2,}',t) for t in tokens)):
        return None,None,'рассыпавшиеся индексы формулы'
    if FOREIGN_CODE.fullmatch(term):
        before=text[max(left,start-95):start]
        after=text[end:min(right,end+95)]
        ring=before+term+after
        definition=re.match(r'\s*[-—–]\s*[А-Яа-яЁё]{3,}',after) or re.search(r'[А-Яа-яЁё]{4,}\s*\($',before)
        graph_line=re.search(r'[.·_─—-]{10,}|(?:—[0-9A-Za-zА-Яа-я]){5,}',ring)
        if not definition and len(term)<=3 and (graph_line or (len(CYR_WORD.findall(ring))<=6 and PLOT_MARK.search(ring))):
            return None,None,'обозначение в нечитаемом графике'
        # A lowercase English word in the middle of an English sentence/table
        # is not a standalone scientific identifier in the Russian article.
        if term.islower() and re.search(r'[a-zA-Z]{2,}\s+$',before) and re.match(r'\s+[a-zA-Z]{2,}\b',after):
            english_prefix=re.search(r'[a-zA-Z\s-]+$',before)
            english_suffix=re.match(r'[a-zA-Z\s-]+',after)
            words=english_prefix.group()+term+english_suffix.group()
            if ENGLISH_CONTEXT.search(words):
                return None,None,'слово внутри параллельного английского текста'
    for op,cl in [('(',')'),('[',']'),('«','»')]:
        if term.count(op)==term.count(cl)+1 and end<right and text[end]==cl:
            return start,end+1,'возвращён примыкающий закрывающий знак'
    return start,end,None

GENERIC = re.compile(
    r'(?:метод|анализ|объект|результат)(?:а|у|ом|е|ы|ов|ам|ами|ах)?'
    r'|данн(?:ые|ых|ым|ыми)|показател(?:ь|я|ю|ем|е|и|ей|ям|ями|ях)'
)

def structural_problem(surface, category, following):
    if GENERIC.fullmatch(normalize_text(surface).strip('.,;:"')):
        return 'generic_word_without_qualifier'
    if re.search(r'°\s*\^|(?<=[А-Яа-яЁё])\^(?=[А-Яа-яЁё])', surface):
        return 'damaged_formula'
    if surface.count('[') > surface.count(']') and re.search(r'\[\s*[\d ,;–-]*$', surface):
        return 'open_citation'
    if '\t' in surface:
        number = r'[+-]?\d+(?:[.,]\d+)?'
        if re.search(r'[А-Яа-яЁё][ \r]*\t[ \r]*[a-z][a-z-]{2,}\b', surface):
            return 'columns_different_languages'
        if re.search(r'(?<!\w)' + number + r'[ ]*\t[ ]*(?:18|19|20)\d{2}\b', surface):
            return 'columns_value_year'
        if re.search(r'\t[ ]*' + number + r'[ ]*\t[ ]*' + number + r'\b', surface):
            return 'columns_multiple_values'
        if category in ('OBJECT','METHOD','METRIC') and re.search(r'[А-Яа-яЁё]{2,}[ ]*\t[ ]*' + number + r'$',surface):
            return 'columns_label_value'
    if re.search(r'(?<!\w)г\.$', surface) and not re.search(r'\d\s*г\.$',surface):
        # Require a proper name plus evidence for a place: a city-forming suffix,
        # a frequent place-name stem, or the name of its country/region in parentheses.
        city = re.match(r'\s+([А-ЯЁ][а-яё-]{2,})(?=\s|[,.;:)])', following)
        if city:
            name = city.group(1).casefold()
            place_name = re.fullmatch(r'.*(?:бург|град|город|поль|ск)(?:а|е|у|ом)?|москв[аеуы]|казан[ьи]|тюмен[ьи]',name)
            region = re.match(r'\s*\([А-ЯЁ][А-Яа-яЁё -]+\)',following[city.end():])
            if place_name or region:
                return 'cut_city_name'
    return None

def clean_span(ann, text, segment_end):
    original = ann['surface']
    start = ann['start'] + len(original) - len(original.lstrip())
    surface = original.strip()
    while surface and surface[-1] in ',;:':
        surface = surface[:-1].rstrip()
    if not surface:
        return None, 'empty_after_trimming'
    end = start + len(surface)
    problem = structural_problem(surface,ann['category'],text[end:min(end+120,segment_end)])
    if problem:
        return None, problem
    if surface != original:
        return dict(ann, surface=surface, start=start, end=end), 'trim'
    return ann, None
