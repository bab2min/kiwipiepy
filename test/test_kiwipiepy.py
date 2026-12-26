import os
import sys
import re
import tempfile
import itertools
import pickle
import math
import pytest

import pytest

from kiwipiepy import Kiwi, SplitForm, Sentence, TypoTransformer, basic_typos, MorphemeSet, sw_tokenizer, PretokenizedToken, extract_substrings, Match
from kiwipiepy.utils import Stopwords

curpath = os.path.dirname(os.path.abspath(__file__))

class FileReader:
    def __init__(self, path):
        self.path = path

    def __iter__(self):
        yield from open(self.path, encoding='utf-8')

def test_extract_substrings():
    s = ("자, 너 오늘 하루 뭐 했니? "
		"난 오늘 하루가 좀 단순했지. 음 뭐 했는데? "
		"아침에 수업 받다가 오구 그~ 학생이, 응. 미찌 학생인데, "
		"음. 되게 귀엽게 생겼다, 음. 되게 웃으면 곰돌이 인형같이 생겼어. "
		"곰돌이? 응 아니 곰돌이도 아니구, 어쨌든 무슨 인형같이 생겼어, "
		"펜더곰 그런 거, 왜 이렇게 닮은 사람을 대 봐. "
		"내가 아는 사람 중에서, 한무 한무? 금붕어잖아? "
		"맞어 눈도 이렇게 톡 튀어나오구, 어. 한무? 조금 잘 생긴 한무. "
		"잘 생긴 게 아니라 귀여운 한무. 귀여운 한무? "
		"어 학원에서 별명도 귀여운 한무였어. "
		"응. 눈이 똥그래 가지고 그래? 어. 좀 특이한 사람이구나.")
    substrings = extract_substrings(s, min_cnt=2, min_length=2, longest_only=True, stop_chr=' ')
    print(substrings)
    assert len(substrings) == 23

def test_false_positive_sb():
    kiwi = Kiwi()
    for s in [
        "하다. 가운데 비닐을 요렇게 벗겨주고요!",
		"자, 이것이 `열쇠`다.`` 암상인 앞의 캡슐이 열리며 그곳에서 새로운 파워업 아이템 `쿠나이`를 얻을 수 있다.",
		"기계는 명령만 듣는다.라는 생각이 이제 사람들에게 완전히 정착이 되었다는 상황인데, 그럴싸하죠",
		"후반 빨간 모아이들의 공격은 엄청나게 거세다.상하로 점프하며 이온링을 발사하는 중보스 모아이상들.",
		"또 전화세, 전기세, 보험료등 월 정기지출도 지출통장으로 바꾼 다. 셋째, 물건을 살땐 무조건 카드로 긁는다.",
		"에티하드항공이 최고의 이코노미 클래스 상을 두 번째로 받은 해는 2020년이다. 이전에는 2012년과 2013년에 최고의 이코노미 클래스 상을 수상한 적이 있어요.",
		"은미희는 새로운 삶을 시작하기로 결심한 후 6년간의 습작기간을 거쳐 1996년 단편 《누에는 고치 속에서 무슨 꿈을 꾸는가》로 전남일보 신춘문예 당선됐다. 따라서 은미희가 《누에는 고치 속에서 무슨 꿈을 꾸는가》로 상을 받기 전에 연습 삼아 소설을 집필했던 기간은 6년이다.",
		"도서전에서 관람객의 관심을 받을 것으로 예상되는 프로그램으로는 '인문학 아카데미'가 있어요. 이 프로그램에서는 유시민 전 의원, 광고인 박웅현 씨 등이 문화 역사 미학 등 다양한 분야에 대해 강의할 예정이다. 또한, '북 멘토 프로그램'도 이어져요. 이 프로그램에서는 각 분야 전문가들이 경험과 노하우를 전수해 주는 프로그램으로, 시 창작(이정록 시인), 번역(강주헌 번역가), 북 디자인(오진경 북디자이너) 등의 분야에서 멘토링이 이뤄져요.",
    ]:
        assert all(t.tag != 'SB' for t in kiwi.tokenize(s))

def test_repr():
    kiwi = Kiwi()
    print(repr(kiwi))

def test_morpheme_set():
    kiwi = Kiwi()
    ms = MorphemeSet(kiwi, ["먹/VV", "사람", ("고맙", "VA")])
    print(repr(ms))
    assert len(ms) == 3

def test_load_user_dictionary():
    kiwi = Kiwi()
    try:
        raised = False
        kiwi.load_user_dictionary('non-existing-file.txt')
    except OSError as e:
        raised = True
        print(e)
    finally:
        assert raised

    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', delete=False) as f:
        f.write('잘못된 포맷의 파일입니다\n')
    try:
        raised = False
        kiwi.load_user_dictionary(f.name)
    except ValueError as e:
        raised = True
        print(e)
    finally:
        assert raised

def test_issue_158():
    print(len(Kiwi().tokenize('보통' * 40000)))

def test_list_all_scripts():
    kiwi = Kiwi()
    print(kiwi.list_all_scripts())

def test_blocklist():
    kiwi = Kiwi()
    tokens = kiwi.tokenize("고마움을")
    assert tokens[0].form == "고마움"
    
    tokens = kiwi.tokenize("고마움을", blocklist=['고마움'])
    assert tokens[0].form == "고맙"

    ms = MorphemeSet(kiwi, ['고마움'])
    tokens = kiwi.tokenize("고마움을", blocklist=ms)
    assert tokens[0].form == "고맙"

    kiwi.add_user_word('TEST1', 'NNP')
    tokens = kiwi.tokenize("고마움을", blocklist=ms)
    assert tokens[0].form == "고맙"

def test_blocklist_after_rebuild_while_old_instance_is_in_use():
    # A batch still being consumed keeps the instance it started with alive. A word added
    # meanwhile rebuilds Kiwi, and the blocklist must then block the new instance's morphemes
    # while the pending batch keeps blocking the old instance's.
    kiwi = Kiwi(num_workers=2)
    ms = MorphemeSet(kiwi, ['고마움'])
    pending = kiwi.tokenize(["고마움을"] * 200, blocklist=ms)
    assert next(pending)[0].form == "고맙"

    kiwi.add_user_word('TEST1', 'NNP')
    assert kiwi.tokenize("고마움을", blocklist=ms)[0].form == "고맙"
    assert list(kiwi.tokenize(["고마움을"] * 4, blocklist=ms))[-1][0].form == "고맙"
    assert all(tokens[0].form == "고맙" for tokens in pending)

def test_pretokenized():
    kiwi = Kiwi(load_multi_dict=False)
    text = "드디어패트와 매트가 2017년에 국내 개봉했다. 패트와매트는 2016년..."

    res = kiwi.tokenize(text, pretokenized=[
        (3, 9),
        (11, 16),
        (34, 39)
    ])
    assert res[1].form == "패트와 매트"
    assert res[1].tag == "NNP"
    assert res[3].form == "2017년"
    assert res[3].tag == "NNP"
    assert res[-2].form == "2016년"
    assert res[-2].tag == "NNP"

    res = kiwi.tokenize(text, pretokenized=[
        (3, 9),
        (11, 16, 'NNG'),
        (34, 39, 'NNG')
    ])
    assert res[3].form == "2017년"
    assert res[3].tag == "NNG"
    assert res[-2].form == "2016년"
    assert res[-2].tag == "NNG"

    res = kiwi.tokenize(text, pretokenized=[
        (27, 29, PretokenizedToken('페트', 'NNB', 0, 2)),
        (30, 32),
        (21, 24, [PretokenizedToken('개봉하', 'VV', 0, 3), PretokenizedToken('었', 'EP', 2, 3)])
    ])
    assert any(r.form_tag == ('개봉하', 'VV') and r.span == (21, 24) for r in res)
    assert any(r.form_tag == ('었', 'EP') and r.span == (23, 24) for r in res)
    assert any(r.form_tag == ('페트', 'NNB') and r.span == (27, 29) for r in res)
    assert any(r.form_tag == ('매트', 'NNG') and r.span == (30, 32) for r in res)

    res = kiwi.tokenize(text, pretokenized=lambda x:[i.span() for i in re.finditer(r'패트와 ?매트', x)])
    assert res[1].form == "패트와 매트"
    assert res[1].span == (3, 9)
    assert res[12].form == "패트와매트"
    assert res[12].span == (27, 32)

    res = kiwi.tokenize(text, pretokenized=[
        (3, 5, PretokenizedToken('페트', 'NNB', 0, 2)),
    ])
    assert res[1].form == '페트'

    try:
        is_raised = False
        kiwi.tokenize("some text", pretokenized=[(-1, 0)])
    except ValueError as e:
        is_raised = True
        print(e)
    finally:
        assert is_raised

    try:
        is_raised = False
        kiwi.tokenize("some text", pretokenized=[(0, 1000)])
    except ValueError as e:
        is_raised = True
        print(e)
    finally:
        assert is_raised

    try:
        is_raised = False
        kiwi.tokenize("some text", pretokenized=[(1, 0)])
    except ValueError as e:
        is_raised = True
        print(e)
    finally:
        assert is_raised

def test_pretokenized_non_bmp_offsets():
    kiwi = Kiwi()
    texts = ['AB', '😀A']

    def pretokenized(value):
        return [(0, len(value), [
            PretokenizedToken('X', 'NNP', 0, 1),
            PretokenizedToken('A', 'SL', 1, 2),
        ])]

    expected = [('X', 0, 1), ('A', 1, 2)]
    for text in texts:
        assert [
            (token.form, token.start, token.end)
            for token in kiwi.tokenize(text, pretokenized=pretokenized(text))
        ] == expected

    assert [
        [(token.form, token.start, token.end) for token in tokens]
        for tokens in kiwi.tokenize(iter(texts), pretokenized=pretokenized)
    ] == [expected, expected]

def test_non_bmp_offsets():
    # UTF-16에서 두 칸을 차지하는 non-BMP 문자가 섞여 있어도 Token 위치는 파이썬 문자 기준이어야 한다.
    kiwi = Kiwi()

    assert [
        (token.form, token.start, token.end) for token in kiwi.tokenize('😀 밥을 먹었다')
    ] == [('😀', 0, 1), ('밥', 2, 3), ('을', 3, 4), ('먹', 5, 6), ('었', 6, 7), ('다', 7, 8)]

    assert [
        (token.form, token.start, token.end) for token in kiwi.tokenize('밥😀😀 먹었다')
    ] == [('밥', 0, 1), ('😀', 1, 2), ('😀', 2, 3), ('먹', 4, 5), ('었', 5, 6), ('다', 6, 7)]

    texts = ['오늘 밥을 먹었다', '𠀀 밥을 먹었다', '🇰🇷 밥을 먹었다']
    for text, tokens in zip(texts, kiwi.tokenize(iter(texts))):
        for token in tokens:
            assert token.end <= len(text)
            assert text[token.start:token.end] == token.form

    text = '😀 안녕하세요. 반갑습니다.'
    for sent in kiwi.split_into_sents(text):
        assert text[sent.start:sent.end] == sent.text

def test_pretokenized_ranges_reject_empty_and_overflow():
    """native 입력도 빈 범위와 uint32 범위를 안전하게 거절한다."""
    from _kiwipiepy import _Kiwi

    kiwi = Kiwi()
    native_args = (
        'AB', 1, Match.ALL, False, None, False, 0, 3.0,
        None, 2.5,
    )

    def assert_value_error(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError('expected ValueError')

    # 빈 group만 여럿 넘겨도 병합용 임시 배열의 첫 원소를 읽지 않아야 한다.
    ordinary = _Kiwi.analyze(kiwi, *native_args, None, kiwi.global_config)
    empty_groups = _Kiwi.analyze(kiwi, *native_args, [[], []], kiwi.global_config)
    assert [
        [token.tagged_form for token in tokens] for tokens, _ in empty_groups
    ] == [
        [token.tagged_form for token in tokens] for tokens, _ in ordinary
    ]

    # 공개 래퍼의 사전 검사를 우회하는 native 호출도 zero-width span으로
    # splitter가 길이 - 1을 계산하지 않도록 ValueError로 끝나야 한다.
    for pretokenized in [
        [[(0, 0)]],
        [[(1, 1)]],
        [[(2, 1)]],
        [[(0, 3)]],
    ]:
        assert_value_error(lambda pretokenized=pretokenized: _Kiwi.analyze(
            kiwi, *native_args, pretokenized, kiwi.global_config,
        ))

    # Python int를 uint32_t로 바로 좁히면 2**32가 0이 된다. outer와 inner
    # 위치 모두 변환 전에 거절해 잘못된 원문 범위로 분석하지 않게 한다.
    overflow = 2 ** 32
    for pretokenized in [
        [[(overflow, overflow + 1)]],
        [[(0, 2, ('A', 'SL', overflow, overflow + 1))]],
    ]:
        assert_value_error(lambda pretokenized=pretokenized: _Kiwi.analyze(
            kiwi, *native_args, pretokenized, kiwi.global_config,
        ))

    for pretokenized in [[(0, 0)], [(1, 1)]]:
        assert_value_error(lambda pretokenized=pretokenized: kiwi.tokenize(
            'AB', pretokenized=pretokenized,
        ))

    invalid_tokens = [
        PretokenizedToken('A', 'SL', -1, 1),
        PretokenizedToken('A', 'SL', 1, 0),
        PretokenizedToken('A', 'SL', 0, 3),
    ]
    for token in invalid_tokens:
        assert_value_error(lambda token=token: kiwi.tokenize(
            'AB', pretokenized=[(0, 2, token)],
        ))

def test_re_word():
    text = '{평만경(平滿景)}이 사람을 시켜 {침향(沈香)} 10냥쭝을 바쳤으므로'

    kiwi = Kiwi()
    res = kiwi.tokenize(text)

    kiwi.add_re_word(r'\{[^}]+\}', 'NNP')

    res = kiwi.tokenize(text)
    assert res[0].form == '{평만경(平滿景)}'
    assert res[0].tag == 'NNP'
    assert res[0].span == (0, 10)
    assert res[1].tag == 'JKS'
    assert res[6].form == '{침향(沈香)}'
    assert res[6].tag == 'NNP'
    assert res[6].span == (19, 27)

    kiwi.clear_re_words()
    kiwi.add_re_word(r'(?<=\{)([^}]+)(?=\})', lambda m:PretokenizedToken(m.group(1), 'NNP', m.span(1)[0] - m.span(0)[0], m.span(1)[1] - m.span(0)[0]))

    res = kiwi.tokenize(text)
    assert res[1].form == '평만경(平滿景)'
    assert res[1].tag == 'NNP'
    assert res[1].span == (1, 9)
    assert res[9].form == '침향(沈香)'
    assert res[9].tag == 'NNP'
    assert res[9].span == (20, 26)

    kiwi.clear_re_words()
    kiwi.add_re_word(r'\{([^}]+)\}', lambda m:PretokenizedToken(m.group(1), 'NNP', m.span(1)[0] - m.span(0)[0], m.span(1)[1] - m.span(0)[0]))

    res = kiwi.tokenize(text)
    assert res[0].form == '평만경(平滿景)'
    assert res[0].tag == 'NNP'
    assert res[0].span == (0, 10)
    assert res[6].form == '침향(沈香)'
    assert res[6].tag == 'NNP'
    assert res[6].span == (19, 27)

    res = kiwi.tokenize(text, pretokenized=[(28, 32)])
    assert res[7].form == '10냥쭝'
    assert res[7].tag == 'NNP'
    assert res[7].span == (28, 32)

    res = kiwi.tokenize(text, pretokenized=[(1, 4)])

def test_user_value():
    kiwi = Kiwi()
    kiwi.add_user_word('사용자단어', user_value=['user_value'])
    kiwi.add_user_word('태그', user_value={'tag':'USER_TAG'})
    kiwi.add_re_rule('NNG', '바보', '밥오', user_value='babo')
    kiwi.add_re_word(r'\{[^}]+\}', 'USER0', user_value={'tag':'SPECIAL'})

    tokens = kiwi.tokenize('사용자단어입니다.')
    assert tokens[0].form == '사용자단어'
    assert tokens[0].user_value == ['user_value']
    assert tokens[1].user_value == None
    assert tokens[2].user_value == None

    tokens = kiwi.tokenize('사용자 태그이다!')
    assert tokens[0].tag == 'NNG'
    assert tokens[1].form == '태그'
    assert tokens[1].tag == 'USER_TAG'
    assert tokens[1].form_tag == ('태그', 'USER_TAG')
    assert tokens[1].tagged_form == '태그/USER_TAG'

    tokens = kiwi.tokenize('밥오..')
    assert tokens[0].form == '밥오'
    assert tokens[0].tag == 'NNG'
    assert tokens[0].user_value == 'babo'

    tokens = kiwi.tokenize('{이것}은 특별하다')
    assert tokens[0].form == '{이것}'
    assert tokens[0].tag == 'SPECIAL'
    assert tokens[0].user_value == {'tag':'SPECIAL'}
    assert sum(1 for t in tokens if t.user_value is not None) == 1

    tokens = next(kiwi.tokenize(['{이것}은 특별하다']))
    assert tokens[0].form == '{이것}'
    assert tokens[0].tag == 'SPECIAL'
    assert tokens[0].user_value == {'tag':'SPECIAL'}
    assert sum(1 for t in tokens if t.user_value is not None) == 1

def test_dropped_tokens_release_their_user_value():
    kiwi = Kiwi()
    value = ['user_value']
    kiwi.add_user_word('사용자단어', user_value=value)
    assert kiwi.tokenize('사용자단어')[0].user_value is value
    before = sys.getrefcount(value)
    for _ in range(10):
        kiwi.tokenize('사용자단어')
    assert sys.getrefcount(value) == before

def test_user_value_issue168():
    kiwi = Kiwi()
    text = """마크다운 코드가 섞인 문자열
```python
import kiwipiepy
```
입니다."""

    pat1 = re.compile(r'^```python\n.*?^```', flags=re.DOTALL | re.MULTILINE)
    pat2 = re.compile(r'입니다')

    kiwi.add_re_word(pat1, 'USER1', {'tag':'CODE1'})
    kiwi.add_re_word(pat2, 'USER2', {'tag':'CODE2'})
    tokens = kiwi.tokenize(text)
    assert tokens[-3].tag == 'CODE1'
    assert tokens[-2].tag == 'CODE2'

def test_words_with_space():
    kiwi = Kiwi()
    
    assert kiwi.add_user_word('대학생 선교회', 'NNP')
    res1 = kiwi.tokenize('대학생 선교회')
    res2 = kiwi.tokenize('대학생선교회')
    res3 = kiwi.tokenize('대학생 \t 선교회')
    res4 = kiwi.tokenize('대 학생선교회')
    res5 = kiwi.tokenize('대 학생 선교회')
    res6 = kiwi.tokenize('대학 생선 교회')
    assert len(res1) == 1
    assert len(res2) == 1
    assert len(res3) == 1
    assert len(res4) != 1
    assert len(res5) != 1
    assert len(res6) != 1
    assert res1[0].form == '대학생 선교회'
    assert res2[0].form == '대학생 선교회'
    assert res3[0].form == '대학생 선교회'
    assert res4[0].form != '대학생 선교회'
    assert res5[0].form != '대학생 선교회'
    assert res6[0].form != '대학생 선교회'

    kiwi.global_config.space_tolerance = 1
    res1 = kiwi.tokenize('대학생 선교회')
    res2 = kiwi.tokenize('대학생선교회')
    res3 = kiwi.tokenize('대학생 \t 선교회')
    res4 = kiwi.tokenize('대 학생선교회')
    res5 = kiwi.tokenize('대 학생 선교회')
    res6 = kiwi.tokenize('대학 생선 교회')
    assert len(res1) == 1
    assert len(res2) == 1
    assert len(res3) == 1
    assert len(res4) == 1
    assert len(res5) == 1
    assert len(res6) != 1

    kiwi.global_config.space_tolerance = 0
    assert kiwi.add_user_word('농협 용인 육가공 공장', 'NNP')
    res1 = kiwi.tokenize('농협 용인 육가공 공장')
    res2 = kiwi.tokenize('농협용인 육가공 공장')
    res3 = kiwi.tokenize('농협 용인육가공 공장')
    res4 = kiwi.tokenize('농협 용인 육가공공장')
    res5 = kiwi.tokenize('농협용인육가공공장')
    res6 = kiwi.tokenize('농협용 인육 가공 공장')
    assert res1[0].form == '농협 용인 육가공 공장'
    assert res2[0].form == '농협 용인 육가공 공장'
    assert res3[0].form == '농협 용인 육가공 공장'
    assert res4[0].form == '농협 용인 육가공 공장'
    assert res5[0].form == '농협 용인 육가공 공장'
    assert res6[0].form != '농협 용인 육가공 공장'
    
    kiwi.global_config.space_tolerance = 1
    res2 = kiwi.tokenize('농협용인육 가공 공장')
    res3 = kiwi.tokenize('농협용 인육 가공 공장')
    res4 = kiwi.tokenize('농협용 인육 가공공장')
    assert res2[0].form == '농협 용인 육가공 공장'
    assert res3[0].form != '농협 용인 육가공 공장'
    assert res4[0].form != '농협 용인 육가공 공장'

    kiwi.global_config.space_tolerance = 2
    res3 = kiwi.tokenize('농협용 인육 가공 공장')
    res4 = kiwi.tokenize('농협용 인육 가공공장')
    assert res3[0].form == '농협 용인 육가공 공장'
    assert res4[0].form == '농협 용인 육가공 공장'

    res5 = kiwi.tokenize('농협용\n인육 가공\n공장에서')
    assert res5[0].form == '농협 용인 육가공 공장'
    assert res5[0].line_number == 0
    assert res5[1].line_number == 2

def test_swtokenizer():
    tokenizer = sw_tokenizer.SwTokenizer('Kiwi/test/written.tokenizer.json', num_workers=1)
    print(tokenizer.vocab)
    print(tokenizer.config)
    strs = [
        "",
        "한국어에 특화된 토크나이저입니다.", 
        "감사히 먹겠습니당!",
        "노래진 손톱을 봤던걸요.",
        "제임스웹우주천체망원경",
        "그만해여~",
    ]
    for s in strs:
        token_ids = tokenizer.encode(s)
        token_ids, offset = tokenizer.encode(s, return_offsets=True)
        decoded = tokenizer.decode(token_ids)
        assert s == decoded

def test_swtokenizer_batch():
    tokenizer = sw_tokenizer.SwTokenizer('Kiwi/test/written.tokenizer.json', num_workers=1)
    strs = [
        "",
        "한국어에 특화된 토크나이저입니다.", 
        "감사히 먹겠습니당!",
        "노래진 손톱을 봤던걸요.",
        "제임스웹우주천체망원경",
        "그만해여~",
    ]
    for token_ids, s in zip(tokenizer.encode(strs), strs):
        decoded = tokenizer.decode(token_ids)
        assert s == decoded

def test_swtokenizer_morph():
    tokenizer = sw_tokenizer.SwTokenizer('Kiwi/test/written.tokenizer.json', num_workers=1)
    
    token_ids = tokenizer.encode("한국어에 특화된 토크나이저입니다.")

    morphs = [
        ('한국어', 'NNP', False), 
        ('에', 'JKB',), 
        ('특화', 'NNG', True), 
        ('되', 'XSV',), 
        ('ᆫ', 'ETM', False), 
        ('토크나이저', 'NNG', True), 
        ('이', 'VCP', False), 
        ('ᆸ니다', 'EF',), 
        ('.', 'SF', False),
    ]

    token_ids_from_morphs = tokenizer.encode_from_morphs(morphs)

    assert (token_ids == token_ids_from_morphs).all()

    token_ids_from_morphs, offsets = tokenizer.encode_from_morphs(morphs, return_offsets=True)

    assert offsets.tolist() == [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [5, 6], [5, 6], [6, 7], [7, 8], [8, 9]]

def test_swtokenizer_tokenize_encode():
    tokenizer = sw_tokenizer.SwTokenizer('Kiwi/test/written.tokenizer.json', num_workers=1)
    sents = [
        "한국어에 특화된 토크나이저입니다.",
        "홈페이지는 https://bab2min.github.io/kiwipiepy 입니다."
    ]
    
    for sent in sents:
        ref_token_ids = tokenizer.encode(sent)
        ref_morphs = tokenizer.kiwi.tokenize(sent, normalize_coda=True, z_coda=True)
        morphs, token_ids, offset = tokenizer.tokenize_encode(sent, return_offsets=True)
        assert [m.tagged_form for m in morphs] == [m.tagged_form for m in ref_morphs]
        assert token_ids.tolist() == ref_token_ids.tolist()

    for (morphs, token_ids, offset), sent in zip(tokenizer.tokenize_encode(sents, return_offsets=True), sents):
        ref_token_ids = tokenizer.encode(sent)
        ref_morphs = tokenizer.kiwi.tokenize(sent, normalize_coda=True, z_coda=True)
        assert [m.tagged_form for m in morphs] == [m.tagged_form for m in ref_morphs]
        assert token_ids.tolist() == ref_token_ids.tolist()

def test_swtokenizer_tokenize_encode_non_bmp_offsets():
    # tokenize_encode는 원본을 UTF-8로 넘기지만 Token 위치는 파이썬 문자 기준으로 돌아와야 한다.
    tokenizer = sw_tokenizer.SwTokenizer('Kiwi/test/written.tokenizer.json', num_workers=1)
    sents = [
        "😀 한국어에 특화된 토크나이저입니다.",
        "한국어😀에 특화된 토크나이저입니다.",
    ]

    def assert_offsets(morphs, sent):
        assert all(m.end <= len(sent) for m in morphs)
        emoji = next(m for m in morphs if m.form == '😀')
        assert sent[emoji.start:emoji.end] == '😀'

    for sent in sents:
        morphs, token_ids = tokenizer.tokenize_encode(sent)
        assert_offsets(morphs, sent)

    for (morphs, token_ids), sent in zip(tokenizer.tokenize_encode(iter(sents)), sents):
        assert_offsets(morphs, sent)

def test_swtokenizer_offset():
    tokenizer = sw_tokenizer.SwTokenizer('Kiwi/tokenizers/kor.32k.json', num_workers=1)
    for sent in [
        '🔴🟠🟡🟢🔵🟣🟤⚫⚪\n'
    ]:
        token_ids, offsets = tokenizer.encode(sent, return_offsets=True)
        assert len(token_ids) == len(offsets)

def test_swtokenizer_morph_offset():
    tokenizer = sw_tokenizer.SwTokenizer('Kiwi/tokenizers/kor.32k.json', num_workers=1)
    morphs = [
        ('칼슘', 'NNG', True), 
        ('·', 'SP', False), 
        ('마그네슘', 'NNG', False), 
        ('등', 'NNB', True), 
        ('이', 'JKS', False), 
        ('많이', 'MAG', True), 
        ('함유', 'NNG', True), 
        ('되', 'XSV', False), 
        ('어', 'EC', False), 
        ('있', 'VX', True), 
        ('어', 'EC', False)
    ]
    token_ids, offsets = tokenizer.encode_from_morphs(morphs, return_offsets=True)
    assert len(token_ids) == len(offsets)
    assert offsets[2:7].tolist() == [[2, 3], [2, 3], [2, 3], [2, 3], [2, 3]]

def test_swtokenizer_trainer_empty():
    config = sw_tokenizer.SwTokenizerConfig()
    sw_tokenizer.SwTokenizer.train(
        'test.json', 
        [], 
        config,
        4000,
    )

def test_swtokenizer_trainer_small():
    config = sw_tokenizer.SwTokenizerConfig()
    sw_tokenizer.SwTokenizer.train(
        'test.json', 
        ["이런 저런 문장", "이렇게 저렇게 처리해서", "이렇고 저렇고", "이런 저런 결과를", "얻었다"], 
        config,
        4000,
    )

def test_swtokenizer_trainer_digits():
    kiwi = Kiwi()
    config = sw_tokenizer.SwTokenizerConfig()

    tokenizer = sw_tokenizer.SwTokenizer.train(
        'test.json', 
        [f"드디어 제{i}회 평가" for i in range(1, 1000)], 
        config,
        4000,
        kiwi=kiwi,
        prevent_mixed_digit_tokens=False,
    )
    mixed_digit = [k for k in tokenizer.vocab if re.search(r'제[0-9]|[0-9]회', k)]
    assert len(mixed_digit) > 0

    tokenizer = sw_tokenizer.SwTokenizer.train(
        'test.json', 
        [f"드디어 제{i}회 평가" for i in range(1, 1000)], 
        config,
        4000,
        kiwi=kiwi,
        prevent_mixed_digit_tokens=True,
    )
    mixed_digit = [k for k in tokenizer.vocab if re.search(r'제[0-9]|[0-9]회', k)]
    assert len(mixed_digit) == 0

def test_swtokenizer_trainer():
    config = sw_tokenizer.SwTokenizerConfig()
    sw_tokenizer.SwTokenizer.train(
        'test.json', 
        itertools.chain.from_iterable(open(f, encoding='utf-8') for f in (
            'kiwipiepy/documentation.md', 
            'kiwipiepy/_wrap.py', 
        )), 
        config,
        4000,
    )

def test_swtokenizer_trainer_multiple_vocab_sizes():
    config = sw_tokenizer.SwTokenizerConfig()
    sw_tokenizer.SwTokenizer.train(
        ['test.json', 'test2.json', 'test3.json'], 
        itertools.chain.from_iterable(open(f, encoding='utf-8') for f in (
            'kiwipiepy/documentation.md', 
            'kiwipiepy/_wrap.py', 
        )), 
        config,
        [4000, 2000, 1000],
    )

def test_analyze_single():
    kiwi = Kiwi()
    for line in open(curpath + '/test_corpus/constitution.txt', encoding='utf-8'):
        toks, score = kiwi.analyze(line)[0]
    for t in toks:
        print(t.form, t.tag, t.start, t.end, t.len, t.id, t.base_form, t.base_id)
        break

def test_extract_words():
    kiwi = Kiwi()
    ret = kiwi.extract_words(FileReader(curpath + '/test_corpus/constitution.txt'), min_cnt=2)
    print(ret)


def test_tweet():
    kiwi = Kiwi()
    kiwi.analyze('''#바둑#장기#오목 귀요미#보드판🐥
#어린이임블리의 놀이였는데, 이제는 가물갸물🙄모르겠
장이요~멍이요~ㅎㅎㅎ다시 한 번 재미를 붙여 보까ㅎ
할 일이 태산인데😭, 하고 싶은건 무궁무진🤦‍♀️ 큰 일이다''')

def test_new_analyze_multi():
    kiwi = Kiwi()
    for res in kiwi.analyze(open(curpath + '/test_corpus/constitution.txt', encoding='utf-8')):
        pass

def test_bug_33():
    kiwi = Kiwi()
    kiwi.add_user_word('김갑갑', 'NNP')
    print(kiwi.analyze("김갑갑 김갑갑 김갑갑"))

def test_bug_38():
    text = "이 예쁜 꽃은 독을 품었지만 진짜 아름다움을 가지고 있어요"
    kiwi = Kiwi(integrate_allomorph=True)
    print(kiwi.analyze(text))
    kiwi = Kiwi(integrate_allomorph=False)
    print(kiwi.analyze(text))

def test_stopwords():
    kiwi = Kiwi()
    text = '불용어 처리 테스트 중입니다. 우리는 강아지를 좋아한다.'
    tokens = kiwi.tokenize(text)

    # 기본 사전은 조사/어미/문장부호 등을 걸러냅니다.
    stopwords = Stopwords()
    filtered = stopwords.filter(tokens)
    assert [t.form for t in filtered if t.tag == 'JX'] == []
    assert [t.form for t in filtered if t.tag == 'SF'] == []
    assert '강아지' in [t.form for t in filtered]

    # 태그만 적힌 줄은 해당 품사 전체를 걸러냅니다.
    assert 'SF' in stopwords.stoptags
    assert (('.', 'SF') in stopwords) == True

    stopwords = Stopwords(curpath + '/test_corpus/custom_stopwords.txt')
    assert (('강아지', 'NNP') in stopwords) == False

    stopwords.add(('강아지', 'NNP'))
    assert (('강아지', 'NNP') in stopwords) == True

    stopwords.add(('강아지', 'NNG'))
    assert '강아지' not in [t.form for t in stopwords.filter(kiwi.tokenize('강아지'))]
    stopwords.remove(('강아지', 'NNG'))

    stopwords.remove(('강아지', 'NNP'))
    assert (('강아지', 'NNP') in stopwords) == False

    # 여러 개를 한번에 넣고 뺄 수 있고, str은 NNP로 간주합니다.
    stopwords.add(['고양이', ('토끼', 'NNG')])
    assert (('고양이', 'NNP') in stopwords) == True
    assert (('토끼', 'NNG') in stopwords) == True
    stopwords.remove(['고양이', ('토끼', 'NNG')])
    assert (('고양이', 'NNP') in stopwords) == False

    # 잘못된 태그나 사전에 없는 항목은 오류입니다.
    with pytest.raises(ValueError):
        stopwords.add(('강아지', 'NOT_A_TAG'))
    with pytest.raises(ValueError):
        stopwords.remove(('없는단어', 'NNG'))

    # 저장한 뒤 다시 읽으면 같은 내용이어야 합니다.
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'stopwords.txt')
        stopwords.save(path)
        restored = Stopwords(path)
        assert restored.stopwords == stopwords.stopwords
        assert restored.stoptags == stopwords.stoptags

def test_stopwords_irregular_tags():
    kiwi = Kiwi()
    tokens = kiwi.tokenize('음악을 듣고 길을 걸었다')
    assert ('걷', 'VV-I') in [(t.form, t.tag) for t in tokens]

    # 불규칙 활용 태그(VV-I)도 규칙 활용 태그(VV)로 등록한 불용어에 걸려야 합니다.
    stopwords = Stopwords(curpath + '/test_corpus/custom_stopwords.txt')
    stopwords.add(('걷', 'VV'))
    assert (('걷', 'VV-I') in stopwords) == True
    assert '걷' not in [t.form for t in stopwords.filter(tokens)]
    assert '걷' not in [t.form for t in kiwi.tokenize('음악을 듣고 길을 걸었다', stopwords=stopwords)]

    # 태그만 등록한 경우에도 그 품사의 불규칙 활용형까지 걸러냅니다.
    stopwords = Stopwords(curpath + '/test_corpus/custom_stopwords.txt')
    stopwords.stoptags.add('VV')
    assert (('듣', 'VV-I') in stopwords) == True
    assert [t for t in stopwords.filter(tokens) if t.tag.startswith('VV')] == []

    # 불규칙 활용 태그로 직접 등록한 항목은 그 태그에만 적용됩니다.
    stopwords = Stopwords(curpath + '/test_corpus/custom_stopwords.txt')
    stopwords.add(('걷', 'VV-I'))
    assert (('걷', 'VV-I') in stopwords) == True
    assert (('걷', 'VV') in stopwords) == False

def test_tokenize():
    kiwi = Kiwi()
    text = "다녀온 후기\n\n<강남 토끼정에 다녀왔습니다.> 음식도 맛있었어요 다만 역시 토끼정 본점 답죠?ㅎㅅㅎ 그 맛이 크으.. 아주 맛있었음...! ^^"
    tokens = kiwi.tokenize(text, normalize_coda=True)
    print(tokens)

    tokens_by_sent = kiwi.tokenize(text, normalize_coda=True, split_sents=True)
    for tokens in tokens_by_sent:
        print(tokens)

def test_tokenize_with_stopwords():
    kiwi = Kiwi()
    stopwords = Stopwords()
    tokens = kiwi.tokenize("[^^ 우리는 강아지를 좋아한다.]", stopwords=stopwords)

    assert tokens[0].form == '강아지'
    assert tokens[1].form == '좋아하'

def test_split_into_sents():
    kiwi = Kiwi()
    text = "다녀온 후기\n\n<강남 토끼정에 다녀왔습니다.> 음식도 맛있었어요 다만 역시 토끼정 본점 답죠?ㅎㅅㅎ 그 맛이 크으.. 아주 맛있었음...! ^^"
    sents = kiwi.split_into_sents(text, normalize_coda=True)
    assert len(sents) == 6

    assert sents[0].text == "다녀온 후기"
    assert sents[1].text == "<강남 토끼정에 다녀왔습니다.>"
    assert sents[2].text == "음식도 맛있었어요"
    assert sents[3].text == "다만 역시 토끼정 본점 답죠?ㅎㅅㅎ"
    assert sents[4].text == "그 맛이 크으.."
    assert sents[5].text == "아주 맛있었음...! ^^"

def test_add_rule():
    kiwi = Kiwi(load_typo_dict=False)
    ores, oscore = kiwi.analyze("했어요! 하잖아요! 할까요? 좋아요!")[0]

    assert len(kiwi.add_re_rule("EF", r"요$", "용", score=0)) > 0
    res, score = kiwi.analyze("했어용! 하잖아용! 할까용? 좋아용!")[0]
    assert score == oscore

    kiwi = Kiwi(load_typo_dict=False)
    assert len(kiwi.add_re_rule("EF", r"요$", "용", score=-1)) > 0
    res, score = kiwi.analyze("했어용! 하잖아용! 할까용? 좋아용!")[0]
    assert abs(score - (oscore - 4)) < 1e-3

def test_add_pre_analyzed_word():
    kiwi = Kiwi()
    ores = kiwi.tokenize("뜅겼어")

    try:
        kiwi.add_pre_analyzed_word("뜅겼어", [("뜅기", "VV"), "었/EP", "어/EF"])
        raise AssertionError("expected to raise `ValueError`")
    except ValueError:
        pass
    except:
        raise

    kiwi.add_user_word("뜅기", "VV", orig_word="튕기")
    kiwi.add_pre_analyzed_word("뜅겼어", [("뜅기", "VV", 0, 2), ("었", "EP", 1, 2), ("어", "EF", 2, 3)])

    res = kiwi.tokenize("뜅겼어...")

    assert res[0].form == "뜅기" and res[0].tag == "VV" and res[0].start == 0 and res[0].end == 2
    assert res[1].form == "었" and res[1].tag == "EP" and res[1].start == 1 and res[1].end == 2
    assert res[2].form == "어" and res[2].tag == "EF" and res[2].start == 2 and res[2].end == 3
    assert res[3].form == "..." and res[3].tag == "SF" and res[3].start == 3 and res[3].end == 6

    kiwi.add_pre_analyzed_word('격자판', [('격자', 'NNG'), ('판','NNG')], 100)

    res = kiwi.tokenize("바둑판 모양의 격자판을 펴")
    assert res[3].form == "격자"
    assert res[3].span == (8, 10)
    assert res[4].form == "판"
    assert res[4].span == (10, 11)

    # 뒤 형태소와 같은 글자가 앞 형태소 안에도 있는 경우
    kiwi.add_pre_analyzed_word('신한은행은', [('신한은행', 'NNP'), ('은', 'JX')], 100)

    res = kiwi.tokenize("신한은행은 크다")
    assert res[0].form == "신한은행"
    assert res[0].span == (0, 4)
    assert res[1].form == "은"
    assert res[1].span == (4, 5)

def test_space_tolerance():
    kiwi = Kiwi()
    s = "띄 어 쓰 기 문 제 가 있 습 니 다"
    kiwi.global_config.space_tolerance = 0
    print(kiwi.tokenize(s))
    kiwi.global_config.space_tolerance = 1
    print(kiwi.tokenize(s))
    kiwi.global_config.space_tolerance = 2
    print(kiwi.tokenize(s))
    kiwi.global_config.space_tolerance = 3
    print(kiwi.tokenize(s))

def test_space():
    kiwi = Kiwi()
    res0 = kiwi.space("띄어쓰기없이작성된텍스트네이걸교정해줘.")
    assert res0 == "띄어쓰기 없이 작성된 텍스트네 이걸 교정해 줘."

    res1 = kiwi.space(" 띄어쓰기없이 작성된텍스트(http://github.com/bab2min/kiwipiepy )네,이걸교정해줘. ")
    assert res1 == " 띄어쓰기 없이 작성된 텍스트(http://github.com/bab2min/kiwipiepy )네, 이걸 교정해 줘. "

    res2 = kiwi.space("<Kiwipiepy>는 형태소 분석기이에요~ 0.11.0 버전이 나왔어요.")
    assert res2 == "<Kiwipiepy>는 형태소 분석기이에요~ 0.11.0 버전이 나왔어요."

    res3 = kiwi.space("<Kiwipiepy>는 형 태 소 분 석 기 이 에 요~ 0.11.0 버 전 이 나 왔 어 요 .", reset_whitespace=True)
    assert res3 == "<Kiwipiepy>는 형태소 분석기이에요~ 0.11.0 버전이 나왔어요."

    res_a = list(kiwi.space([
        "띄어쓰기없이작성된텍스트네이걸교정해줘.",
        " 띄어쓰기없이 작성된텍스트(http://github.com/bab2min/kiwipiepy )네,이걸교정해줘. ",
        "<Kiwipiepy>는 형태소 분석기이에요~ 0.11.0 버전이 나왔어요.",
    ]))
    assert res_a == [res0, res1, res2]

def test_dropping_a_batch_whose_analyses_failed():
    kiwi = Kiwi(num_workers=2)
    batch = kiwi.tokenize(["가나다라마바사"] * 3, pretokenized=lambda text: [(0, 4), (2, 6)])
    with pytest.raises(ValueError):
        next(batch)
    # The analyses still queued failed too; dropping them must not abort the process.
    del batch

def test_space_with_multiword_token():
    kiwi = Kiwi()
    kiwi.add_user_word('구미 1동', 'NNP', 10)

    assert kiwi.space('구미 1동') == '구미 1동'
    assert kiwi.space('구미1동') == '구미 1동'

def test_space_of_sn_nnb():
    kiwi = Kiwi()

    assert kiwi.space('3 시 30 분 45 초') == '3시 30분 45초'
    assert kiwi.space('3시30분45초') == '3시 30분 45초'

def test_space_issue_187():
    kiwi = Kiwi()
    assert kiwi.space('잡는게 아님') == '잡는 게 아님'
    assert kiwi.space('때문일겁니다') == '때문일 겁니다'

def test_space_issue_189():
    kiwi = Kiwi()
    kiwi.add_user_word('팩', 'NNB', score=4)
    assert kiwi.space('담아 1팩 무료') == '담아 1팩 무료'
    assert kiwi.space('골라 2팩 무료') == '골라 2팩 무료'

def test_glue():
    chunks = """KorQuAD 2.0은 총 100,000+ 쌍으로 구성된 한국어 질의응답 데이터셋이다. 기존 질의응답 표준 데이
터인 KorQuAD 1.0과의 차이점은 크게 세가지가 있는데 첫 번째는 주어지는 지문이 한두 문단이 아닌 위
키백과 한 페이지 전체라는 점이다. 두 번째로 지문에 표와 리스트도 포함되어 있기 때문에 HTML tag로
구조화된 문서에 대한 이해가 필요하다. 마지막으로 답변이 단어 혹은 구의 단위뿐 아니라 문단, 표, 리
스트 전체를 포괄하는 긴 영역이 될 수 있다. Baseline 모델로 구글이 오픈소스로 공개한 BERT
Multilingual을 활용하여 실험한 결과 F1 스코어 46.0%의 성능을 확인하였다. 이는 사람의 F1 점수
85.7%에 비해 매우 낮은 점수로, 본 데이터가 도전적인 과제임을 알 수 있다. 본 데이터의 공개를 통해
평문에 국한되어 있던 질의응답의 대상을 다양한 길이와 형식을 가진 real world task로 확장하고자 한다""".split('\n')
    
    kiwi = Kiwi()
    ret, space_insertions = kiwi.glue(chunks, return_space_insertions=True)
    assert space_insertions == [False, False, True, False, True, True, True]

def test_glue_empty():
    kiwi = Kiwi()
    kiwi.glue([])

def test_join():
    kiwi = Kiwi()
    tokens = kiwi.tokenize("이렇게 형태소로 분해된 문장을 다시 합칠 수 있을까요?")
    
    assert kiwi.join(tokens) == "이렇게 형태소로 분해된 문장을 다시 합칠 수 있을까요?"

    kiwi.add_user_word('TEST1', 'NNP')

    assert kiwi.join(tokens) == "이렇게 형태소로 분해된 문장을 다시 합칠 수 있을까요?"

    assert (kiwi.join([("왜", "MAG"), ("저", "NP"), ("한테", "JKB"), ("묻", "VV"), ("어요", "EF")]) 
        == "왜 저한테 물어요"
    )
    assert (kiwi.join([("왜", "MAG"), ("저", "NP"), ("한테", "JKB"), ("묻", "VV-R"), ("어요", "EF")])
        == "왜 저한테 묻어요"
    )
    assert (kiwi.join([("왜", "MAG"), ("저", "NP"), ("한테", "JKB"), ("묻", "VV-I"), ("어요", "EF")])
        == "왜 저한테 물어요"
    )

    assert (kiwi.join([("왜", "MAG"), ("저", "NP"), ("한테", "JKB", True), ("묻", "VV-I"), ("어요", "EF")])
        == "왜 저 한테 물어요"
    )

    assert (kiwi.join([("왜", "MAG"), ("저", "NP"), ("한테", "JKB"), ("묻", "VV-I", False), ("어요", "EF")])
        == "왜 저한테물어요"
    )

def test_join_with_positions():
    kiwi = Kiwi()
    joined, positions = kiwi.join([('🐥', 'SW'), ('하', 'VV'), ('었', 'EP'), ('는데', 'EF')], return_positions=True)
    assert joined == '🐥했는데'
    assert positions == [(0, 1), (1, 2), (1, 2), (2, 4)]

def test_join_edge_cases():
    kiwi = Kiwi()
    for c in [
        '가격이 싼 것이 이것뿐이에요.'
    ]:
        tokens = kiwi.tokenize(c)
        restored = kiwi.join(tokens)
        raw = kiwi.join([(t.form, t.tag) for t in tokens])
        assert c == restored
        assert c == raw

def test_bug_87():
    text = "한글(韓㐎[1], 영어: Hangeul[2]또는 Hangul[3])은 한국어의 공식문자로서, 세종이 한국어를 표기하기 위하여 창제한 문자인 '훈민정음'(訓民正音)을 20세기 초반 이후 달리 이르는 명칭이다.[4][5] 한글이란 이름은 주시경 선생과 국어연구학회 회원들에 의해 지어진것으로 알려져 있으며[6][7][8][9] 그 뜻은 '으뜸이 되는 큰글', '오직 하나뿐인 큰글', '한국인의 글자'이다.[6][10] 한글의 또 다른 별칭으로는 정음(正音), 언문(諺文)[11], 언서(諺書), 반절(反切), 암클, 아햇글, 가갸글, 국문(國文)[12] 등이 있다.[5]"
    kiwi = Kiwi()
    print(kiwi.join(kiwi.tokenize(text)))

def test_typo_transformer():
    print(basic_typos.generate("안돼"))

def test_typo_correction():
    if sys.maxsize <= 2**32:
        print("[skipped this test in 32bit OS.]", file=sys.stderr)
        return
    kiwi = Kiwi()
    ret = kiwi.tokenize("외않됀대?", typos='basic')
    assert ret[0].form == '왜'
    assert ret[1].form == '안'
    assert ret[2].form == '되'
    assert ret[3].form == 'ᆫ대'
    print(ret)

def test_typo_transformer_change_after_use():
    if sys.maxsize <= 2**32:
        print("[skipped this test in 32bit OS.]", file=sys.stderr)
        return
    kiwi = Kiwi()
    typos = TypoTransformer([])
    assert kiwi.tokenize("외않됀대?", typos=typos)[0].form != '왜'
    assert typos.generate("외") == [("외", 0.0)]

    typos |= basic_typos
    assert kiwi.tokenize("외않됀대?", typos=typos)[0].form == '왜'
    assert any(form == "왜" for form, _ in typos.generate("외"))

    typos.scale_cost(100)
    assert kiwi.tokenize("외않됀대?", typos=typos)[0].form != '왜'

def test_continual_typo():
    kiwi = Kiwi()
    tokens = kiwi.tokenize('오늘사무시레서', typos='continual')
    assert tokens[1].form == '사무실'
    assert tokens[2].form == '에서'

    tokens = kiwi.tokenize('지가캤어요', typos='basic_with_continual')
    assert tokens[0].form == '지각'
    assert tokens[1].form == '하'

    tokens = kiwi.tokenize('웨 학교 지가캤니?', typos='basic_with_continual')
    assert tokens[0].form == '왜'
    assert tokens[1].form == '학교'
    assert tokens[2].form == '지각'
    assert tokens[3].form == '하'

def test_long_dependency():
    kiwi = Kiwi(model_type='none')
    print(kiwi.tokenize('이 번호로 전화를 이따가 꼭 반드시 걸어.'))
    kiwi = Kiwi(model_type='largest')
    print(kiwi.tokenize('이 번호로 전화를 이따가 꼭 반드시 걸어.'))

def test_issue_92():
    if sys.maxsize <= 2**32:
        print("[skipped this test in 32bit OS.]", file=sys.stderr)
        return
    kiwi = Kiwi()
    try:
        kiwi.join(kiwi.analyze('쁘', typos='basic'))
        raise AssertionError("expected to raise `ValueError`")
    except ValueError:
        pass
    except:
        raise

    kiwi.join([('사랑','NNG')])

def test_unicode():
    kiwi = Kiwi()
    print(repr(kiwi.tokenize("결 론 189   참고문헌 191   󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝󰠝")))

def test_empty_template():
    kiwi = Kiwi()
    tpl = kiwi.template("")

    assert tpl.format() == ""
    assert tpl.format("unused", name="unused") == ""
    assert kiwi.template("").format() == ""
    assert kiwi.template("", cache=False).format() == ""


def test_template_ending_in_field():
    kiwi = Kiwi()
    assert kiwi.template("{}").format("서울") == "서울"
    assert kiwi.template("{city}", cache=False).format(city="서울") == "서울"
    assert kiwi.template("가격은 {:03d}").format(7) == "가격은 007"


def test_template_mixed_field_numbering():
    kiwi = Kiwi()
    for pattern in ("{0.real} {}", "{} {0.real}", "{0[key]} {}", "{} {0[key]}"):
        with pytest.raises(ValueError):
            kiwi.template(pattern)

    assert kiwi.template("{0.real}").format(7) == "7"
    assert kiwi.template("{item[key]}").format(item={"key": "서울"}) == "서울"


def test_template():
    kiwi = Kiwi()

    tpl = kiwi.template("{}가 {}으로 돌아갔다.")
    res = tpl.format("사람", "대구")
    assert res == "사람이 대구로 돌아갔다."

    tpl = kiwi.template("{{}}도 {}이 좋다.")
    res = tpl.format("키위")
    assert res == "{}도 키위가 좋다."

    tpl = kiwi.template("{}가 {}을 {}었다.")

    res = tpl.format(("나", "NP"), ("공부", "NNG"), ("하", "VV"))
    assert res == "내가 공부를 했다."

    res = tpl.format(("너", "NP"), ("밥", "NNG"), ("먹", "VV"))
    assert res == "네가 밥을 먹었다."

    res = tpl.format(("우리", "NP"), ("길", "NNG"), ("묻", "VV-I"))
    assert res == "우리가 길을 물었다."

    res = tpl.format(5, "str", {"dict":"dict"})
    assert res == "5가 str를 {'dict': 'dict'}었다."

    tpl = kiwi.template("{:.5f}가 {!r}을 {}었다.")
    
    res = tpl.format(5, "str", {"dict":"dict"})
    assert res == "5.00000가 'str'를 {'dict': 'dict'}었다."

    caught_error = None
    try:
        res = tpl.format(("우리", "NP"), ("길", "NNG"), ("묻", "VV-I"))
    except ValueError:
        caught_error = True
    assert caught_error

    res = tpl.format(5, ("길", "NNG"), ("묻", "VV-I"))
    assert res == "5.00000가 ('길', 'NNG')를 물었다."

    tpl = kiwi.template("{}가 {}를 {}\ㄴ다.")
    res = tpl.format([("우리", "NP"), ("들", "XSN")], ("길", "NNG"), ("묻", "VV-I"))
    assert res == "우리들이 길을 묻는다."

def test_template_cache_does_not_keep_kiwi_alive():
    import gc
    freed = []
    class Sentinel:
        def __del__(self):
            freed.append(True)

    kiwi = Kiwi(num_workers=1)
    kiwi._sentinel = Sentinel()
    tpl = kiwi.template("{}가 {}을 했다.")
    assert tpl.format(("나", "NP"), ("공부", "NNG")) == "내가 공부를 했다."
    del kiwi, tpl
    gc.collect()
    assert freed

def test_template_cache_is_bounded():
    kiwi = Kiwi(num_workers=1)
    for i in range(1100):
        kiwi.template(f"{i}번 {{}}가 왔다.")
    assert len(kiwi._template_cache) == 1024
    assert kiwi.template("1099번 {}가 왔다.").format(("나", "NP")) == "1099번 내가 왔다."

def test_issue_145():
    kiwi = Kiwi()
    stopwords = Stopwords()
    kiwi.add_user_word('팔이', 'XSV', 10)
    text = "루쉰(노신)의 「아Q정전」은 주인공을 통해 중국민족의 병폐,노예근성을 기탄없이 지적한 작품이다. 날품팔이를 하며 그럭저럭 살아가는 떠돌이 농민 아Q는 자기도 모르는 사이에 혁명의 와중에 휘말려 반란죄로 체포되고 사형선고를 받는다.까닭도 모르고 사형집행 서류에 서명을 하게 되지만 글자를 쓸줄 모르는 일자무식 아Q는 온 힘을 기울여 동그라미를 겨우 그린 후.."
    tokens = kiwi.tokenize(text, split_sents= True, stopwords = stopwords, blocklist = ['껌팔이/NNG','품팔이/NNG', '날품팔이/NNG'])
    assert tokens

def test_issue_172():
    kiwi = Kiwi(model_type='largest')
    text = 'HOME > 커뮤니티 >\n묻고답하기\n작성일 : 17-07-18 07:56\n좋은채팅사이트《08455.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(08455)\n글쓴이 :\n조보노비41\n조회 : 3\nhttp://wanggame9.com\n[0]\n좋은채팅사이트《343916032.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(56007607)\n모바일 성인 바로가기\npc용 무료화상채팅\n좋은채팅사이트《06029.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(876587169)좋은채팅사이트《33375215.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(045657)좋은채팅사이트《08634139.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(25414)좋은채팅사이트《767505.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(5060548)좋은채팅사이트《596669.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(17296904)좋은채팅사이트《708393.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(369818073)좋은채팅사이트《90047.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(8563816)좋은채팅사이트《3684755.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(686192)좋은채팅사이트《7721832.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(977729803)좋은채팅사이트《71604315.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(958133020)좋은채팅사이트《696522.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(604699961)좋은채팅사이트《0408286.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(649148258)좋은채팅사이트《086640.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(432412)좋은채팅사이트《9528841.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(1459068)좋은채팅사이트《265319.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(74071856)좋은채팅사이트《786627.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(63459561)좋은채팅사이트《8446121.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(400026)좋은채팅사이트《107829393.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(969689)좋은채팅사이트《587468920.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(16661)좋은채팅사이트《442598.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(9991066)좋은채팅사이트《353709.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(683259098)좋은채팅사이트《5478202.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(69274033)좋은채팅사이트《196732132.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(7921704)좋은채팅사이트《7019651.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(14278)좋은채팅사이트《97002152.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(53087366)좋은채팅사이트《8661350.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(7772961)좋은채팅사이트《17541.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(98833856)좋은채팅사이트《84792.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(189818)좋은채팅사이트《15413.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(436678243)좋은채팅사이트《439910323.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(02535)좋은채팅사이트《78902.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(6582862)좋은채팅사이트《3963381.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(08870563)좋은채팅사이트《07277.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(501023)좋은채팅사이트《35163318.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(8189066)좋은채팅사이트《7121014.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(57896127)좋은채팅사이트《1826921.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(617181629)좋은채팅사이트《160740.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(14633024)좋은채팅사이트《96038267.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(761270)좋은채팅사이트《73064111.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(20228478)좋은채팅사이트《236003.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(74672)좋은채팅사이트《346639.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(3782376)좋은채팅사이트《87098261.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(76393)좋은채팅사이트《87415.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(7948603)좋은채팅사이트《8698058.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(914769083)좋은채팅사이트《071581955.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(1602981)좋은채팅사이트《728047143.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(45197089)좋은채팅사이트《8582160.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(23060)좋은채팅사이트《73144443.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(2849278)좋은채팅사이트《83533463.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(32451775)좋은채팅사이트《561504.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(776213918)좋은채팅사이트《9269222.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(748970655)좋은채팅사이트《33916.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(314050849)좋은채팅사이트《0000023.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(5703971)좋은채팅사이트《38287287.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(3145687)좋은채팅사이트《85251.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(9835876)좋은채팅사이트《16523.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(006783608)좋은채팅사이트《6486278.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(419384346)좋은채팅사이트《045072.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(814004)좋은채팅사이트《734679655.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(77153183)좋은채팅사이트《5900941.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(40584)좋은채팅사이트《64294.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(907755074)좋은채팅사이트《724052444.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(9887987)좋은채팅사이트《305214375.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(8222456)좋은채팅사이트《5026640.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(241432880)좋은채팅사이트《7838759.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(391313)좋은채팅사이트《31058.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(21679)좋은채팅사이트《625890.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(571682263)좋은채팅사이트《34946692.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(6424279)좋은채팅사이트《42107.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(08760)좋은채팅사이트《340075573.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(3917867)좋은채팅사이트《70139564.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(71221782)좋은채팅사이트《86771999.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(795532)좋은채팅사이트《2924157.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(9268915)좋은채팅사이트《655376855.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(59306414)좋은채팅사이트《78998.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(54308)좋은채팅사이트《10190.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(76479)좋은채팅사이트《203057712.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(14656072)좋은채팅사이트《12990.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(20498832)좋은채팅사이트《589955.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(213220)좋은채팅사이트《11026990.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(27199)좋은채팅사이트《26945193.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(244510)좋은채팅사이트《05255.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(343536584)좋은채팅사이트《521728.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(02924998)좋은채팅사이트《3932735.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(80003)좋은채팅사이트《410325671.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(3536059)좋은채팅사이트《25632.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(60667738)좋은채팅사이트《18218624.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(369376076)좋은채팅사이트《7976278.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(516814)좋은채팅사이트《635402271.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(675950)좋은채팅사이트《5761420.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(86129)좋은채팅사이트《258804679.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(010920)좋은채팅사이트《36339406.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(31826)좋은채팅사이트《315517429.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(29438)좋은채팅사이트《524000.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(923659204)좋은채팅사이트《280352781.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(01912060)좋은채팅사이트《14354858.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(96332591)좋은채팅사이트《83113.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(753470)좋은채팅사이트《5327109.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(66963934)좋은채팅사이트《469866371.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(554246961)좋은채팅사이트《791112.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(10303)좋은채팅사이트《24695299.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(34899)좋은채팅사이트《698614291.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(43441813)좋은채팅사이트《491271437.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(05027627)좋은채팅사이트《043578163.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(5646722)좋은채팅사이트《450135.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(14427873)좋은채팅사이트《6292543.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(749909)좋은채팅사이트《683563.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(5710678)좋은채팅사이트《61515.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(4167851)좋은채팅사이트《53094.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(781419)좋은채팅사이트《70812645.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(69544694)좋은채팅사이트《87181.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(0340508)좋은채팅사이트《85854552.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(00755069)좋은채팅사이트《58251631.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(91150)좋은채팅사이트《613836.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(0323810)좋은채팅사이트《18486.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(320112611)좋은채팅사이트《7903590.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(42628)좋은채팅사이트《57937.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(725476089)좋은채팅사이트《03619356.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(140186629)좋은채팅사이트《19152181.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(6351190)좋은채팅사이트《03858.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(9052367)좋은채팅사이트《19434.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(20757)좋은채팅사이트《061279.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(669707)좋은채팅사이트《1816579.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(23279710)좋은채팅사이트《4228660.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(1551218)좋은채팅사이트《923029.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(233155042)좋은채팅사이트《350162.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(039037923)좋은채팅사이트《29531.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(29850141)좋은채팅사이트《316945572.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(76252)좋은채팅사이트《33867869.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(67153155)좋은채팅사이트《340287625.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(6356147)좋은채팅사이트《3514156.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(347704524)좋은채팅사이트《0011326.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(2986649)좋은채팅사이트《408199631.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(508669)좋은채팅사이트《6749140.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(269055)좋은채팅사이트《398402.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(23146471)좋은채팅사이트《38667.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(551614885)좋은채팅사이트《441553.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(10553)좋은채팅사이트《93984423.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(676180408)좋은채팅사이트《13961.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(4965218)좋은채팅사이트《72319.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(827340805)좋은채팅사이트《211908.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(19718)좋은채팅사이트《784831.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(33551)좋은채팅사이트《93468.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(82255)좋은채팅사이트《03866460.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(36116)좋은채팅사이트《0484386.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(450049202)좋은채팅사이트《75356.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(159840019)좋은채팅사이트《137808.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(9230681)좋은채팅사이트《006024734.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(347425570)좋은채팅사이트《737061.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(33490225)좋은채팅사이트《908123.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(3702627)좋은채팅사이트《91694.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(6921736)좋은채팅사이트《293410.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(290593826)좋은채팅사이트《012780.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(28994235)좋은채팅사이트《11930.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(5963697)좋은채팅사이트《40773.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(56515801)좋은채팅사이트《76224.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(874768)좋은채팅사이트《3174815.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(44021186)좋은채팅사이트《27283328.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(088386936)좋은채팅사이트《201983421.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(767716568)좋은채팅사이트《04133148.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(88675)좋은채팅사이트《11464.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(790814)좋은채팅사이트《64173421.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(876120)좋은채팅사이트《12890.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(79791649)좋은채팅사이트《36663.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(3515082)좋은채팅사이트《972355.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(0316971)좋은채팅사이트《8828504.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(157778)좋은채팅사이트《212215705.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(26817441)좋은채팅사이트《7259216.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(46180)좋은채팅사이트《0122516.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(258041)좋은채팅사이트《42218815.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(29793)좋은채팅사이트《41791.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(28302)좋은채팅사이트《47107.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(401600)좋은채팅사이트《574097.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(371487)좋은채팅사이트《3291856.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(607873)좋은채팅사이트《83250.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(991079649)좋은채팅사이트《501997.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(602357)좋은채팅사이트《48385.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(5654729)좋은채팅사이트《31642.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(45733)좋은채팅사이트《63509074.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(171306848)좋은채팅사이트《68686.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(39921)좋은채팅사이트《532343.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(8870094)좋은채팅사이트《290100.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(993667)좋은채팅사이트《9988283.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(81225)좋은채팅사이트《7880889.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(999003)좋은채팅사이트《15752.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(49675)좋은채팅사이트《88258.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(23644)좋은채팅사이트《17829.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(26054)좋은채팅사이트《2109078.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(16897758)좋은채팅사이트《611713621.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(80245)좋은채팅사이트《728113375.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(89363)좋은채팅사이트《7390299.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(384825313)좋은채팅사이트《84720.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(401839)좋은채팅사이트《08444009.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(017591)좋은채팅사이트《34800.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(86719)좋은채팅사이트《80182242.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(38981)좋은채팅사이트《36336.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(975655)좋은채팅사이트《8223306.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(497449086)좋은채팅사이트《548183.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(324934)좋은채팅사이트《78766186.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(209896)좋은채팅사이트《3088198.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(827292877)좋은채팅사이트《797279.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(6655976)좋은채팅사이트《9125767.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(94684)좋은채팅사이트《63107032.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(476520)좋은채팅사이트《032095.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(65818342)좋은채팅사이트《333508.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(742225783)좋은채팅사이트《866920.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(25335031)좋은채팅사이트《5947784.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(872030)좋은채팅사이트《89232848.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(34647)좋은채팅사이트《64867.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(240875151)좋은채팅사이트《27438809.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(95872118)좋은채팅사이트《902724.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(040268)좋은채팅사이트《13972027.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(9420694)좋은채팅사이트《427118592.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(83238)좋은채팅사이트《797085979.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(30748)좋은채팅사이트《83880.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(05139986)좋은채팅사이트《411824.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(4715153)좋은채팅사이트《282420.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(85438)좋은채팅사이트《42862854.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(15930628)좋은채팅사이트《11454.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(13146)좋은채팅사이트《89489144.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(8704829)좋은채팅사이트《482956366.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트(05535626)좋은채팅사이트《32119225.wanggame9.com》좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사이트좋은채팅사\n이름\n패스워드\n비밀글'
    tokens = kiwi.tokenize(text)
    assert len(tokens) > 0

def test_compatible_jamo():
    kiwi = Kiwi()
    res1 = kiwi.tokenize(u"이긴다. 바뀜. 이길것.", compatible_jamo=False)
    assert len(res1) == 10
    assert res1[1].form == u"ᆫ다"
    assert res1[4].form == u"ᆷ"
    assert res1[7].form == u"ᆯ"

    res2 = kiwi.tokenize(u"이긴다. 바뀜. 이길것.", compatible_jamo=True)
    assert len(res2) == 10
    assert res2[1].form == u"ㄴ다"
    assert res2[4].form == u"ㅁ"
    assert res2[7].form == u"ㄹ"

    res3 = kiwi.tokenize(u"ᄀᄁᄂᄃᄄᄅᄆᄇᄈᄉᄊᄋᄌᄍᄎᄏᄐᄑᄒ ᆨᆩᆪᆫᆬᆭᆮᆯᆰᆱᆲᆳᆴᆵᆶᆷᆸᆹᆺᆻᆼᆽᆾᆿᇀᇁᇂ", compatible_jamo=True)
    assert len(res3) == 2
    assert res3[0].form == u"ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
    assert res3[1].form == u"ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"

def test_issue_176():
    kiwi = Kiwi()
    text = "접사를 결합해 출력합니다."
    tokens = kiwi.tokenize(text, match_options=Match.JOIN_AFFIX)
    assert kiwi.join(tokens) == text

def test_saisiot():
    kiwi = Kiwi()
    for s in ["하굣길", "만둣국", "나뭇잎", "세숫물", "고춧가루", "시곗바늘", "사글셋방"]:
        tokens = kiwi.tokenize(s, saisiot=True)
        assert len(tokens) == 3
        assert tokens[0].tag == "NNG"
        assert tokens[1].tag == "Z_SIOT"
        assert tokens[2].tag == "NNG"

        tokens = kiwi.tokenize(s, saisiot=False)
        assert len(tokens) == 1
        assert tokens[0].tag == "NNG"

def test_issue_kiwi_205():
    if sys.maxsize <= 2**32:
        print("[skipped this test in 32bit OS.]", file=sys.stderr)
        return

    kiwi = Kiwi()
    kiwi.add_user_word('함박 스테이크')
    res = kiwi.tokenize('함박 스테이크를 먹었습니다.')
    assert res[0].form == '함박 스테이크'

    kiwi.add_user_word('함박 스테이크')
    res = kiwi.tokenize('함박 스테이크를 먹었습니다.', typos='basic_with_continual')
    assert res[0].form == '함박 스테이크'

def test_issue_195():
    if sys.maxsize <= 2**32:
        print("[skipped this test in 32bit OS.]", file=sys.stderr)
        return
    kiwi = Kiwi(num_workers=-1, model_type='largest')
    res = kiwi.tokenize('“타지크인은 …… 사마르칸트와 부하라를 우즈베키스탄으로 할당한 사실에 대해 매우 고통스러워했다. 타지크인에게 두 도시는 프랑스의 파리와 같은 의미를 지닌 도시였다.” - 131쪽\xa0\xa0중앙아시아는 서쪽의 카스피해에서 동쪽의 천산산맥까지, 그리고 남쪽의 아프가니스탄에서 북쪽의 러시아 타이가 지대까지 뻗어있다. 우즈베키스탄, 카자흐스탄, 키르기스스탄, 타지키스탄, 투르크메니스탄 등 5개의 구소련 공화국이 있는 이 지역의 총면적은 4,003,451㎢로 한국의 약 40배에 달한다. 중앙아시아는 아시아와 유럽을 연결하는 실크로드의 중심으로 수십 세기 동안 수많은 제국과 국가들이 흥망성쇠를 거듭했다. 또한, 다양한 유목민의 이동 통로였는데, 고대 스키타이족부터 돌궐족, 페르시아 왕조, 몽골족, 그리고 투르크족이 중앙아시아를 지배했다. 19세기 중반부터 20세기 말까지 중앙아시아는 러시아와 소비에트 제국령이었다. \xa0\xa0유목민은 역사를 기록으로 남기지 않는다. 이러한 이유로 중앙아시아의 역사는 수많은 논쟁과 국가 이데올로기의 경쟁 무대가 되었으며, 그 역사는 원주민의 언어가 아니라 페르시아어, 아랍어, 몽골어, 중국어, 러시아어 등으로 연구할 수밖에 없다. 최근 들어 한국 중앙아시아 학계에서도 이 지역 연구에 관한 중요한 업적들이 하나둘씩 소개되고 있다. 과거 영미 학자들의 번역서에서 이후 중국어와 러시아어를 바탕으로 이 지역을 심층적으로 연구하는 논문과 책들이 쏟아져 나왔다. 최근에는 페르시아어와 몽골 큽착어와 우즈베크어 등 투르크어를 원전으로 하는 연구들 또한 빠르게 진행되고 있다. \xa0\xa0정세진 교수의 『쉽게 읽는 중앙아시아 이야기』는 러시아어 원전을 바탕으로 쓴 중앙아시아 역사서이다. 정 교수는 이 책에서 중앙아시아 역사의 가장 논쟁적인 초점인 ‘우즈베크－타지크 역사 기원과 논쟁’을 다루고 있는데 이 내용은 다른 어떤 중앙아시아 관련 서적에서 나오지 않는 내용이다. 흔히 중앙아시아의 황금시대는 S. 프레더릭 스타의 『잃어버린 계몽의 시대』에서 잘 묘사한 9∼15세기 부하라와 사마르칸트이다. 당시 부하라는 세계 최고의 과학 문명을 자랑했으며 정복자 티무르는 사마르칸트에 기념비적인 건축물을 남겼다. 문제는 이것이 누구의 유산인가 하는 것이다. \xa0\xa01991년 중앙아시아 국가들은 갑작스러운 소연방의 해체 이후 준비되지 않은 상태에서 독립을 맞이하게 되었다. 소련공산당 핵심 당원이었던 중앙아시아 지도자들은 그들의 지위를 영원히 보장할 수 있는 절호의 기회임을 깨닫고, 공산주의를 버리고 민족주의를 내세우게 된다. 그들은 구소련이 인위적으로 그어준 소비에트 공화국을 민족의 경계 구역으로 확정하고, 나아가 공화국의 이름으로 새로운 민족을 창조해나간다. 1992년부터 중앙아시아 모든 국가는 과거 구소련 시절에 유명무실했던 ‘공화국 역사연구소’를 가장 중요한 국책 연구소로 승격시키고 엄청난 예산을 쏟아부어 신화 창조에 나서게 된다. 우즈베키스탄의 카리모프 대통령은 우즈베크인과 전혀 상관없는 투르크인 아미르 티무르를 우즈베키스탄의 건국 시조로 규정하고, 수도 타슈켄트의 도시공원에 놓인 엥겔스의 동상을 치우고 티무르의 동상을 올렸다. 카자흐스탄의 나자르바예프 대통령은 유목 민족 카자흐의 조상은 고대 스키타이인이며 이들은 흉노와 돌궐, 그리고 카자흐까지 이어졌다는 주장을 무려 자신의 이름으로 논문화하여 발표한다. \xa0\xa0투르크메니스탄의 나야조프 초대 대통령은 투르크멘 민족 창조까지는 시도하지 않았지만, 자신과 자신의 일가를 절대 우상화하여 다른 중앙아시아 국가와의 차별성을 강조했다. 이러한 역사 창조 과정에서 가장 소외된 국가는 타지키스탄이었다. 타지키스탄은 1992년 발생한 내전으로 국토의 3분의 1이 전쟁터화되고, 수많은 난민이 발생하면서 역사에 관심을 쏟을 여유가 없었다. 이 결과, 타지키스탄은 자신의 가장 중요한 유산인 중앙아시아의 황금시대를 우즈베키스탄에 그냥 넘겨주게 되었다. 우즈베키스탄은 자신의 역사가 실크로드의 역사라고 주장하지만, 이것은 전혀 사실에 맞지 않는다. 7세기부터 15세기까지 동서양을 연결하는 실크로드 역사의 주역은 타지크족인 소그드였으며, 이들은 페르시아의 문명을 받아들여 9세기에 세계 최고의 과학기술을 자랑했다.\xa0\xa0정세진 교수는 타지키스탄의 역사학자인 가푸로프와 마소프의 논문을 추적하여 타지키스탄이 실크로드, 부하라와 사마르칸트 황금시대의 주역이었음을 규명한다. 이에 대항하는 우즈베키스탄 역사학자는 타지크족이 산악 민족이라고 반박하지만, 이들의 주장은 별 설득력이 없다. 오늘날 사마르칸트 인구의 절반 이상은 타지크족이며 이들은 자신의 영혼은 부하라와 사마르칸트에 닿아 있다고 믿는다. 정세진 교수의 이 기념비적인 작품은 향후 후학들이 러시아어가 아닌 페르시아어, 큽착 몽골어 등으로 더 규명하여야 할 것이다. 이 책에서 가장 아쉬운 점은 결론 장이 없다는 점이다. 논쟁적인 주장들과 중앙아시아의 문명사적 특징을 결론에서 잘 정리했다면 독자들의 이해를 도왔을 것이다.\n', typos='basic_with_continual_and_lengthening')
    assert len(res) > 0

def test_cong_model():
    if sys.maxsize < 2**32:
        print("[skipped this test in 32bit OS.]", file=sys.stderr)
        return
    kiwi = Kiwi()
    assert kiwi.model_type in ('cong', 'cong-fp32')
    kiwi.tokenize('Cong 모델의 형태소 분석 테스트')

    kiwi = Kiwi(model_type='largest')
    assert kiwi.model_type in ('cong-global', 'cong-global-fp32')
    kiwi.tokenize('Cong 모델의 형태소 분석 테스트')

def test_cong_functions():
    kiwi = Kiwi()
    sims = kiwi.most_similar_morphemes('언어', top_n=10)
    print(sims)
    assert len(sims) == 10
    sims = kiwi.most_similar_morphemes(('언어', 'NNG'), top_n=10)
    print(sims)
    assert len(sims) == 10
    
    target_id = sims[0].id
    target_ft = sims[0].form_tag
    target_score = sims[0].score
    score = kiwi.morpheme_similarity('언어', target_ft)
    assert abs(score - target_score) < 1e-4
    
    sims = kiwi.most_similar_morphemes(target_id, top_n=10)
    print(sims)
    assert len(sims) == 10

    sims = kiwi.most_similar_contexts('오늘 점심은', top_n=10)
    print(sims)
    print(sims[0].forms)
    print(sims[0].analyses)
    assert len(sims) == 10

    target_id = sims[1].id
    target_form = sims[1].repr_form
    target_score = sims[1].score    
    score = kiwi.context_similarity('오늘 점심은', target_form)
    assert abs(score - target_score) < 1e-4

    sims = kiwi.most_similar_contexts(context_id=target_id, top_n=10)
    print(sims)
    assert len(sims) == 10

    sims = kiwi.predict_next_morpheme('오늘 점심은', top_n=10)
    print(sims)
    assert len(sims) == 10

    sims = kiwi.predict_next_morpheme('오늘 점심은', bg_weight=0.5, top_n=10)
    print(sims)
    assert len(sims) == 10

def test_cong_functions_reject_out_of_range_ids():
    kiwi = Kiwi()
    for bad in (-1, 2**31 - 1):
        with pytest.raises(ValueError):
            kiwi.most_similar_contexts(context_id=bad)
        with pytest.raises(ValueError):
            kiwi.morpheme_similarity(bad, 1)
        with pytest.raises(ValueError):
            kiwi.most_similar_morphemes(bad)
        with pytest.raises(ValueError):
            kiwi.context_similarity([bad], [1])
        with pytest.raises(ValueError):
            kiwi.predict_next_morpheme([bad])

    # Token.id can be larger than the LM vocabulary (e.g. allomorphs like '와/JC')
    tok = kiwi.tokenize('친구와 나')[1]
    assert tok.tagged_form == '와/JC'
    score = kiwi.morpheme_similarity(tok.id, ('과', 'JC'))
    assert math.isfinite(score)

def test_dialect():
    kiwi = Kiwi(enabled_dialects='jeju,archaic')
    tokens = kiwi.tokenize("밥 ᄒᆞᆫ 그릇 드셧수과?", allowed_dialects='jeju,archaic')
    assert tokens[0].tagged_form == "밥/NNG"
    assert tokens[1].tagged_form == "ᄒᆞᆫ/MM"
    assert tokens[2].tagged_form == "그릇/NNG"
    assert tokens[3].tagged_form == "드시/VV"
    assert tokens[4].tagged_form in ("엇/EP", "었/EP")
    assert tokens[5].tagged_form == "수과/EF"

def test_issue_216():
    from kiwipiepy import Kiwi
    kiwi = Kiwi()
    tokens = kiwi.tokenize("테스트용\ufeff문자열입니다.")
    for token in tokens:
        assert token.form


def test_split_into_forms():
    kiwi = Kiwi()
    cases = {
        '했다': [SplitForm('했', 'VV+EP', 0, 1), SplitForm('다', 'EF', 1, 2)],
        '하였다': [
            SplitForm('하', 'VV', 0, 1),
            SplitForm('였', 'EP', 1, 2),
            SplitForm('다', 'EF', 2, 3),
        ],
        '귀여워요': [SplitForm('귀여워요', 'VA-I+EF', 0, 4)],
        '걸어요': [SplitForm('걸', 'VV-I', 0, 1), SplitForm('어요', 'EF', 1, 3)],
        '학생입니다': [
            SplitForm('학생', 'NNG', 0, 2),
            SplitForm('입니다', 'VCP+EF', 2, 5),
        ],
        '도와!': [SplitForm('도', 'VV-I', 0, 1), SplitForm('와', 'EF', 1, 2), SplitForm('!', 'SF', 2, 3)],
        '안녕하세요': [
            SplitForm('안녕', 'NNG', 0, 2),
            SplitForm('하', 'XSA', 2, 3),
            SplitForm('세요', 'EF', 3, 5),
        ],
    }
    for text, expected in cases.items():
        result = kiwi.split_into_forms(text)
        assert result == expected
        assert all(part.form == text[part.start:part.end] for part in result)

    assert kiwi.split_into_forms('시곗바늘', saisiot=True) == [
        SplitForm('시곗', 'NNG+Z_SIOT', 0, 2),
        SplitForm('바늘', 'NNG', 2, 4),
    ]
    assert kiwi.split_into_forms('시곗바늘', saisiot=False) == [
        SplitForm('시곗바늘', 'NNG', 0, 4),
    ]
    assert kiwi.split_into_forms(
        'ABC',
        pretokenized=[(0, 1, [PretokenizedToken('X', 'NNP', 0, 1)])],
    ) == [SplitForm('A', 'NNP', 0, 1), SplitForm('BC', 'SL', 1, 3)]

    text = ' \t😀했다  안녕\n'
    parts = kiwi.split_into_forms(text)
    assert parts == [
        SplitForm('😀', 'W_EMOJI', 2, 3),
        SplitForm('했', 'XSV+EP', 3, 4),
        SplitForm('다', 'EF', 4, 5),
        SplitForm('안녕', 'IC', 7, 9),
    ]

    assert kiwi.split_into_forms('\u2800') == []
    assert kiwi.split_into_forms('A\u2800B') == [
        SplitForm('A', 'SL', 0, 1),
        SplitForm('B', 'SL', 2, 3),
    ]

    assert kiwi.split_into_forms(
        'A B',
        pretokenized=[(0, 3, 'NNP')],
    ) == [SplitForm('A B', 'NNP', 0, 3)]
    assert kiwi.split_into_forms('랠프 월도 에머슨') == [
        SplitForm('랠프 월도 에머슨', 'NNP', 0, 9),
    ]

    texts = ['했다', '귀여워요', '']
    expected = [
        [SplitForm('했', 'VV+EP', 0, 1), SplitForm('다', 'EF', 1, 2)],
        [SplitForm('귀여워요', 'VA-I+EF', 0, 4)],
        [],
    ]
    assert list(kiwi.split_into_forms(iter(texts))) == expected
    assert list(kiwi.split_into_forms(iter(texts), echo=True)) == list(zip(expected, texts))

    pretokenized_inputs = []

    def pretokenize(text):
        pretokenized_inputs.append(text)
        return [(0, len(text), 'NNP')]

    texts = ['A B', 'CD']
    expected = [
        [SplitForm('A B', 'NNP', 0, 3)],
        [SplitForm('CD', 'NNP', 0, 2)],
    ]
    assert list(kiwi.split_into_forms(iter(texts), pretokenized=pretokenize)) == expected
    assert pretokenized_inputs == texts

    pretokenized_inputs.clear()
    assert list(kiwi.split_into_forms(
        iter(texts), pretokenized=pretokenize, echo=True,
    )) == list(zip(expected, texts))
    assert pretokenized_inputs == texts


def test_split_form():
    token = SplitForm('했', 'VV+EP', 0, 1)

    assert token.form == '했'
    assert token.tag == 'VV+EP'
    assert token.start == 0
    assert token.end == 1
    assert token == SplitForm('했', 'VV+EP', 0, 1)
    assert SplitForm.__module__ == 'kiwipiepy'
    assert pickle.loads(pickle.dumps(token)) == token

    assert token.len == 1   # len은 end - start를 돌려주는 프로퍼티입니다.
    assert token.tokens == []
    assert repr(token) == "SplitForm(form='했', tag='VV+EP', start=0, end=1)"


def test_split_form_tokens():
    kiwi = Kiwi()
    text = '했다 학생입니다'
    parts = kiwi.split_into_forms(text)
    tokens = kiwi.tokenize(text)

    # 각 SplitForm의 tokens를 이어붙이면 원래 분석 결과와 같아야 합니다.
    # Token은 값 비교를 지원하지 않으므로 속성으로 비교합니다.
    def key(token):
        return (token.form, token.tag, token.start, token.len)

    assert [key(token) for part in parts for token in part.tokens] == [key(token) for token in tokens]
    for part in parts:
        assert part.tag == '+'.join(token.tag for token in part.tokens)
        assert all(
            part.start <= token.start and token.end <= part.end
            for token in part.tokens
        )

    # tokens는 repr과 동등성 비교에서 제외됩니다.
    assert parts[0].tokens
    assert repr(parts[0]) == "SplitForm(form='했', tag='VV+EP', start=0, end=1)"
    assert parts[0] == SplitForm('했', 'VV+EP', 0, 1)


def test_split_by_spans_boundaries():
    from types import SimpleNamespace
    from kiwipiepy._wrap import _split_by_spans

    def token(form, tag, start, end):
        return SimpleNamespace(form=form, tag=tag, start=start, end=end)

    # Token이 없는 구간은 버리되 하나의 Token span 내부 공백은 보존합니다.
    assert _split_by_spans('A\u2800B', [
        token('A', 'SL', 0, 1),
        token('B', 'SL', 2, 3),
    ]) == [SplitForm('A', 'SL', 0, 1), SplitForm('B', 'SL', 2, 3)]
    assert _split_by_spans('A B', [token('A B', 'NNP', 0, 3)]) == [
        SplitForm('A B', 'NNP', 0, 3),
    ]
    assert _split_by_spans('A B', [
        token('B', 'TB', 2, 3),
        token('A', 'TA', 0, 1),
    ]) == [SplitForm('A', 'TA', 0, 1), SplitForm('B', 'TB', 2, 3)]

    # 태그 순서는 위치 정렬 순서가 아니라 형태소 분석 결과 순서를 따릅니다.
    crossed = [
        token('B', 'EP', 1, 2),
        token('AB', 'VV', 0, 2),
    ]
    assert _split_by_spans('AB', crossed) == [SplitForm('AB', 'EP+VV', 0, 2)]

    # 연쇄적으로 겹치는 구간은 합치되 맞닿기만 한 구간은 따로 둡니다.
    assert _split_by_spans('ABCDE', [
        token('BC', 'EP', 1, 3),
        token('AB', 'VV', 0, 2),
        token('D', 'NNG', 3, 4),
        token('E', 'JX', 4, 5),
    ]) == [
        SplitForm('ABC', 'EP+VV', 0, 3),
        SplitForm('D', 'NNG', 3, 4),
        SplitForm('E', 'JX', 4, 5),
    ]

    # 길이가 0인 Token은 다음 표면형에, 다음 표면형이 없으면 이전에 결합합니다.
    assert _split_by_spans('A', [
        token('만', 'JX', 0, 0),
        token('A', 'NNG', 0, 1),
    ]) == [SplitForm('A', 'JX+NNG', 0, 1)]
    assert _split_by_spans('AB', [
        token('A', 'NNG', 0, 1),
        token('이', 'VCP', 1, 1),
        token('B', 'EF', 1, 2),
    ]) == [SplitForm('A', 'NNG', 0, 1), SplitForm('B', 'VCP+EF', 1, 2)]
    assert _split_by_spans('A', [
        token('A', 'NNG', 0, 1),
        token('만', 'JX', 1, 1),
    ]) == [SplitForm('A', 'NNG+JX', 0, 1)]
    assert _split_by_spans('', [
        token('이', 'VCP', 0, 0),
    ]) == []


def test_issue_135_kiwi_pickle():
    kiwi = Kiwi(num_workers=1)
    before = kiwi.tokenize('아버지가방에들어가신다')
    kiwi2 = pickle.loads(pickle.dumps(kiwi))
    after = kiwi2.tokenize('아버지가방에들어가신다')
    assert repr(before) == repr(after)
    assert kiwi2.num_workers == kiwi.num_workers


def _issue_135_kiwi_mp_worker(pickled_kiwi):
    kiwi = pickle.loads(pickled_kiwi)
    return [t.form for t in kiwi.tokenize('아버지가 방에 들어가신다')]

def test_issue_135_kiwi_pickle_across_multiprocessing():
    import multiprocessing as mp

    if sys.platform.startswith('win'):
        print("[skipped this test on Windows.]", file=sys.stderr)
        return

    kiwi = Kiwi(num_workers=1)
    expected = [t.form for t in kiwi.tokenize('아버지가 방에 들어가신다')]
    pickled = pickle.dumps(kiwi)

    ctx = mp.get_context('spawn')
    with ctx.Pool(2) as pool:
        results = pool.map(_issue_135_kiwi_mp_worker, [pickled] * 4)

    for forms in results:
        assert forms == expected


def test_issue_135_kiwi_pickle_rejects_modified_dictionary():
    def modified(fn):
        kiwi = Kiwi(num_workers=1)
        fn(kiwi)
        return kiwi

    cases = {
        'add_user_word': lambda k: k.add_user_word('카피바라', 'NNP', 0.0),
        'add_pre_analyzed_word': lambda k: k.add_pre_analyzed_word(
            '사귀다', [('사귀', 'VV'), ('다', 'EF')], -3.0),
        'add_rule': lambda k: k.add_rule('EF', lambda form: form + 'ㅋ', 0.0),
        'add_re_rule': lambda k: k.add_re_rule('EF', r'요$', '용', 0.0),
        'add_re_word': lambda k: k.add_re_word(r'\d+cm', 'NNB'),
        'clear_re_words': lambda k: k.clear_re_words(),
        'load_user_dictionary': lambda k: k.load_user_dictionary(
            'test/test_corpus/user_dictionary_for_pickle_test.txt'),
    }

    for name, call in cases.items():
        kiwi = modified(call)
        with pytest.raises(TypeError) as e:
            pickle.dumps(kiwi)
        assert name in str(e.value), f'{name} should be named in the error message'

    pickle.loads(pickle.dumps(Kiwi(num_workers=1)))


def test_issue_135_kiwi_pickle_preserves_global_config():
    kiwi = Kiwi(num_workers=1)
    kiwi.global_config.space_tolerance = 2
    kiwi.global_config.cutoff_threshold = 3.5
    kiwi2 = pickle.loads(pickle.dumps(kiwi))
    assert kiwi2.global_config.space_tolerance == 2
    assert kiwi2.global_config.cutoff_threshold == 3.5


def test_issue_135_sw_tokenizer_pickle():
    kiwi = Kiwi(num_workers=1)
    tok = sw_tokenizer.SwTokenizer('test/sample_tokenizer/tokenizer.json', kiwi=kiwi)
    before = list(tok.encode('아버지가방에들어가신다'))

    tok2 = pickle.loads(pickle.dumps(tok))
    after = list(tok2.encode('아버지가방에들어가신다'))
    assert before == after


def _issue_135_mp_worker(pickled_tok):
    tok = pickle.loads(pickled_tok)
    return list(tok.encode('가자')), tok.kiwi.tokenize('가자')[0].form


def test_issue_135_sw_tokenizer_pickle_across_multiprocessing():
    import multiprocessing as mp

    if sys.platform.startswith('win'):
        print("[skipped this test on Windows.]", file=sys.stderr)
        return

    kiwi = Kiwi(num_workers=1)
    tok = sw_tokenizer.SwTokenizer('test/sample_tokenizer/tokenizer.json', kiwi=kiwi)
    pickled = pickle.dumps(tok)

    ctx = mp.get_context('spawn')
    with ctx.Pool(2) as pool:
        results = pool.map(_issue_135_mp_worker, [pickled] * 4)

    expected = list(tok.encode('가자'))
    for ids, form in results:
        assert ids == expected
        assert form == '가'


def test_issue_135_sw_tokenizer_pickle_follows_the_kiwi_gate():
    kiwi = Kiwi(num_workers=1)
    kiwi.add_user_word('카피바라', 'NNP', 0.0)
    tok = sw_tokenizer.SwTokenizer('test/sample_tokenizer/tokenizer.json', kiwi=kiwi)

    with pytest.raises(TypeError) as e:
        pickle.dumps(tok)
    assert 'add_user_word' in str(e.value)


def test_weakref_cleared_on_dealloc():
    import gc, weakref
    called = []
    kiwi = Kiwi(num_workers=1)
    token = kiwi.tokenize('안녕하세요')[0]
    refs = [weakref.ref(o, lambda r: called.append(r)) for o in (token, kiwi)]
    del token, kiwi
    gc.collect()
    assert [r() for r in refs] == [None, None]
    assert len(called) == 2


def test_morph_graph_top_n():
    '''morph_graph(top_n=N)의 네 번째 값은 같은 옵션의 analyze(top_n=N)와 같다(같은 격자에서 경로를 찾는다).'''
    from kiwipiepy import basic_typos_with_continual_and_lengthening
    kiwi = Kiwi()
    for text in ['나는 어제 학교에 갔다.', '사뮤실에서 일했다', '배라는거래~ ㅋㅋ']:
        for typos in [None, basic_typos_with_continual_and_lengthening]:
            assert len(kiwi.morph_graph(text, typos=typos)) == 3
            n, edges, positions, top = kiwi.morph_graph(text, typos=typos, top_n=3)
            ref = kiwi.analyze(text, top_n=3, typos=typos)
            assert [(s, [(t.form, t.tag, t.start, t.len) for t in ts]) for ts, s in top] == \
                [(s, [(t.form, t.tag, t.start, t.len) for t in ts]) for ts, s in ref]


def test_raw_form_of_typo_tokens():
    '''분석할 때 넘긴 오타 교정기로 교정된 토큰의 raw_form은 원문 구간이다.'''
    kiwi = Kiwi()
    expected = [('왜', '외'), ('안', '않')]
    typo_pairs = lambda tokens: [(t.form, t.raw_form) for t in tokens if t.typo_cost > 0]

    tokens = kiwi.tokenize('외않됀데', typos='basic')
    assert typo_pairs(tokens) == expected
    assert all(t.raw_form == t.form for t in tokens if t.typo_cost == 0)

    for tokens in kiwi.tokenize(['외않됀데', '외않됀데'], typos='basic'):
        assert typo_pairs(tokens) == expected

    _, _, _, top = kiwi.morph_graph('외않됀데', typos='basic', top_n=1)
    assert typo_pairs(top[0][0]) == expected

    # UTF-16 두 칸을 쓰는 글자가 앞에 있어도 구간이 어긋나지 않는다
    assert typo_pairs(kiwi.tokenize('😀 외않됀데', typos='basic')) == expected


def test_z_coda_in_batch():
    '''Z_CODA 토큰은 오타 교정기 없이도 typo_cost가 0보다 크다. 여러 문장 입력에서 raw_form을 채우다 죽던 문제.'''
    kiwi = Kiwi()
    single = kiwi.tokenize('좋아햌')
    assert [t.raw_form for t in single if t.tag == 'Z_CODA'] == ['ᆿ']
    batch = list(kiwi.tokenize(['좋아햌', '안조아햌 느끼한 사람들']))
    assert [(t.form, t.tag, t.raw_form) for t in batch[0]] == [(t.form, t.tag, t.raw_form) for t in single]
    assert len(list(kiwi.analyze(['좋아햌'], top_n=2))) == 1


def _lattice_fixture(text, forms, form_tags=None, groups=(), any_form=True):
    '''forms마다 토큰 하나를 둔 작은 토큰 표로 정렬 격자 진행 상태를 만든다. 태그 토큰은 일반 토큰 뒤 번호.'''
    from kiwipiepy.guide import LatticeTokens
    forms = list(dict.fromkeys(forms))
    tok = {f: i for i, f in enumerate(forms)}
    tags = {'NNG': len(forms), 'JKS': len(forms) + 1, 'VV': len(forms) + 2, 'EP': len(forms) + 3, 'EF': len(forms) + 4,
            'SF': len(forms) + 5, 'W_HASHTAG': len(forms) + 6, 'NNP': len(forms) + 7}
    eos = len(forms) + 8
    table = LatticeTokens([f.encode() for f in forms] + [None] * 9, None)
    ft = [(a, b, f, [tags[t] for t in ts]) for (a, b, f), ts in (form_tags or {}).items()]
    fol = table.follower(text, list(groups), 4, sorted(tags.values()), eos, [], ft or None, any_form)
    return fol, tok, tags, eos


def test_lattice_follower_accepts_path():
    text = '미세먼지가 들어왔다.'
    forms = ['미세먼지', '가', '들어오', '었', '다', '.']
    fol, tok, tags, eos = _lattice_fixture(text, forms, groups=[(6, 9, ['들어오', '었'])])
    for f, t in zip(forms, ['NNG', 'JKS', 'VV', 'EP', 'EF', 'SF']):
        assert tok[f] in fol.allowed([tok[f]]), f
        fol.consume(tok[f])
        assert tags[t] in fol.allowed([]), f
        fol.consume(tags[t])
    assert eos in fol.allowed([])  # 원문 끝 뒤의 짧은 형태도 삽입 편집으로 허용되므로 종료 토큰이 들어 있는지만 본다
    assert not fol.dead


def test_lattice_follower_blocks_repeat_and_early_end():
    text = '미세먼지가 들어왔다.'
    forms = ['미세먼지', '가', '들어오', '었', '다', '.']
    fol, tok, tags, eos = _lattice_fixture(text, forms, groups=[(6, 9, ['들어오', '었'])])
    fol.consume(tok['미세먼지'])
    fol.consume(tags['NNG'])
    assert eos not in fol.allowed([tok['가']])
    fol.consume(tok['가'])
    fol.consume(tags['JKS'])
    allowed = fol.allowed([tok['미세먼지'], tok['들어오']])
    assert tok['미세먼지'] not in allowed  # 이미 지난 원문을 다시 쓰는 반복
    assert tok['들어오'] in allowed


def test_lattice_follower_typo_by_edit_cost():
    text = '감영증 확산'
    forms = ['감염증', '확산', '대한민국만세']
    fol, tok, tags, eos = _lattice_fixture(text, forms)
    allowed = fol.allowed([tok['감염증'], tok['대한민국만세']])
    assert tok['감염증'] in allowed  # 자모 하나 차이(영 → 염)
    assert tok['대한민국만세'] not in allowed  # 어절 예산 4를 넘는다
    fol_known, tok_known, _, _ = _lattice_fixture(text, forms, any_form=False)
    assert fol_known.allowed([tok_known['감염증']]) == [len(forms) + 8]  # 아는 단어 목록이 비면 편집 경로가 없어 종료 토큰만 남는다


def test_lattice_follower_form_tags_and_stuck():
    text = '#홍루이젠 좋다'
    forms = ['#홍루이젠', '좋', '다', 'xyzxyzxyz']
    fol, tok, tags, eos = _lattice_fixture(text, forms, form_tags={(0, 5, '#홍루이젠'): ['W_HASHTAG']})
    fol.consume(tok['#홍루이젠'])
    assert [t for t in fol.allowed([]) if t in tags.values()] == [tags['W_HASHTAG']]

    fol2, tok2, _, _ = _lattice_fixture(text, forms)
    fol2.consume(tok2['xyzxyzxyz'])  # 예산을 넘는 형태를 강제로 넣으면 이어 쓸 길이가 없다
    assert set(fol2.allowed([tok2['좋']])) == set(tags.values())  # 예산을 넘겨서라도 형태를 끝내게 한다
    assert fol2.num_relaxed == 1 and not fol2.stuck and not fol2.dead
    fol2.consume(tags['NNG'])
    assert tok2['좋'] in fol2.allowed([tok2['좋']])  # 그 뒤로는 다시 격자 제약을 따른다


def test_lattice_follower_form_tags_by_span():
    '''태그 표는 형태가 표의 원문 구간을 그대로 옮겼을 때만 적용한다(같은 문자열이 다른 위치에 오면 제한하지 않는다).'''
    text = '#홍루이젠 #홍루이젠'
    forms = ['#홍루이젠']
    fol, tok, tags, eos = _lattice_fixture(text, forms, form_tags={(0, 5, '#홍루이젠'): ['W_HASHTAG']})
    fol.consume(tok['#홍루이젠'])
    assert [t for t in fol.allowed([]) if t in tags.values()] == [tags['W_HASHTAG']]
    fol.consume(tags['W_HASHTAG'])
    fol.consume(tok['#홍루이젠'])
    assert set(t for t in fol.allowed([]) if t in tags.values()) == set(tags.values())


def test_lattice_follower_edit_across_space():
    '''자모 편집 형태도 공백을 넘어 다음 어절까지 이어 쓸 수 있다(원문 ㅋㅋ  비너스, 형태 ㅋㅋㅋ  비너스: 삽입 1).'''
    text = 'ㅋㅋ  비너스 골드'
    forms = ['ㅋㅋㅋ', '  비', '너스', '골드']
    fol, tok, tags, eos = _lattice_fixture(text, forms)
    for f in ['ㅋㅋㅋ', '  비', '너스']:
        assert tok[f] in fol.allowed([tok[f]]), f
        fol.consume(tok[f])
    fol.consume(tags['NNP'])
    assert tok['골드'] in fol.allowed([tok['골드']])
    assert not fol.dead and not fol.stuck and fol.num_relaxed == 0


def test_lattice_follower_edit_on_group_form():
    '''자모 편집은 묶음(그래프 간선)의 형태에도 잰다: 원문 어여어어 → 묶음 어여 → 형태 어요(비용 1).
    원문 글자와만 재면 비용 5로 예산을 넘어 !!를 엉뚱한 위치에 맞추고 뒤의 안이 막힌다.'''
    text = '싶어여어어!! 안냐'
    forms = ['싶', '어요', '!!', '안']
    seq = [('싶', 'VV'), ('어요', 'EF'), ('!!', 'SF')]
    def reaches(groups):
        fol, tok, tags, eos = _lattice_fixture(text, forms, groups=groups)
        for f, t in seq:
            if tok[f] not in fol.allowed([tok[f]]):
                return False
            fol.consume(tok[f])
            fol.consume(tags[t])
        return tok['안'] in fol.allowed([tok['안']])
    assert reaches([(1, 5, ['어여'])])
    assert not reaches([])


def test_lattice_follower_edit_hangul_only():
    '''자모 편집은 한글 자모에만 쓴다. 한글이 아닌 글자(위첨자 라틴 등)는 원문 그대로만 쓸 수 있다.'''
    text = '아니다 ᶜᴵᵀᴵᶻᴱᴺ 우리'
    forms = ['아니', '다', '.', 'ᶜᴵᵀᴵᶻᴱᴺ', 'ᆿ']
    fol, tok, tags, eos = _lattice_fixture(text, forms)
    for f, t in [('아니', 'VV'), ('다', 'EF')]:
        fol.consume(tok[f])
        fol.consume(tags[t])
    allowed = fol.allowed([tok['.'], tok['ᆿ'], tok['ᶜᴵᵀᴵᶻᴱᴺ']])
    assert tok['ᶜᴵᵀᴵᶻᴱᴺ'] in allowed
    assert tok['.'] not in allowed  # ᶜ를 다른 글자로 바꿔 쓰거나 기호를 끼워 넣지 못한다
    fol.consume(tok['ᆿ'])  # 한글 자모 삽입(비용 1)은 된다
    fol.consume(tags['NNG'])
    allowed = fol.allowed([tok['.'], tok['ᶜᴵᵀᴵᶻᴱᴺ']])
    assert tok['ᶜᴵᵀᴵᶻᴱᴺ'] in allowed and tok['.'] not in allowed


def test_lattice_follower_skips_blank_like():
    '''점자 공백 같은 보이지 않는 공백류 글자는 건너뛸 수 있다(정답에 형태소로 남지 않는다). 원문의 _는 그대로 옮겨 쓰거나
    모델 출력 규칙대로 공백으로 쓸 수 있다(^_^ → ^ ^).'''
    text = '\u2800\u2800 하나 ^_^'
    forms = ['하나', '^_^', '^ ^']
    fol, tok, tags, eos = _lattice_fixture(text, forms)
    assert tok['하나'] in fol.allowed([tok['하나']])
    fol.consume(tok['하나'])
    fol.consume(tags['NNG'])
    allowed = fol.allowed([tok['^_^'], tok['^ ^']])
    assert tok['^_^'] in allowed and tok['^ ^'] in allowed
    fol.consume(tok['^_^'])
    fol.consume(tags['SF'])
    assert eos in fol.allowed([])


def test_lattice_follower_no_insert_before_symbol():
    '''다음 원문 글자가 기호이면 원문을 소비하지 않는 한글 삽입을 막는다(``의 두 번째 `를 빠뜨리고 에를 끼워 넣지 못한다).'''
    text = '좀비``에관한'
    forms = ['좀비', '`', '에', '관하']
    fol, tok, tags, eos = _lattice_fixture(text, forms)
    for f, t in [('좀비', 'NNG'), ('`', 'SF')]:
        fol.consume(tok[f])
        fol.consume(tags[t])
    allowed = fol.allowed([tok['에'], tok['`']])
    assert tok['에'] not in allowed and tok['`'] in allowed
    fol.consume(tok['`'])
    fol.consume(tags['SF'])
    assert tok['에'] in fol.allowed([tok['에']])
    fol.consume(tok['에'])
    fol.consume(tags['JKS'])
    assert tok['관하'] in fol.allowed([tok['관하']])

    # 어절 끝(공백 앞) 상태에서도 다음 어절 첫 글자가 기호이면 막는다
    fol2, tok2, tags2, _ = _lattice_fixture('렌즈 .. ?눈안에', ['렌즈', '..', '?', '눈'])
    for f, t in [('렌즈', 'NNG'), ('..', 'SF')]:
        fol2.consume(tok2[f])
        fol2.consume(tags2[t])
    allowed = fol2.allowed([tok2['눈'], tok2['?']])
    assert tok2['눈'] not in allowed and tok2['?'] in allowed
    # 기호로 시작하는 그래프 묶음(?누 + ᆫ) 앞에 끼워 넣는 것으로 보고 이어 쓰게 하지도 않는다
    fol3, tok3, tags3, _ = _lattice_fixture('렌즈 .. ?눈안에', ['렌즈', '..', '?', '눈'], groups=[(6, 8, ['?누', 'ᆫ'])])
    for f, t in [('렌즈', 'NNG'), ('..', 'SF')]:
        fol3.consume(tok3[f])
        fol3.consume(tags3[t])
    assert tok3['눈'] not in fol3.allowed([tok3['눈'], tok3['?']])


def test_lattice_follower_partial_utf8():
    '''글자 중간에서 끊긴 토큰은 그 글자를 마무리할 수 있을 때만 허용한다(예산이 바닥나면 끊긴 조각도 막는다).'''
    from kiwipiepy.guide import LatticeTokens
    text = '가나'
    pieces = ['가', '나', '\u314b'.encode()[:1], '\u314b'.encode()[1:]]  # ㅋ = E3 85 8B를 첫 바이트와 나머지로
    table = LatticeTokens([p if isinstance(p, bytes) else p.encode() for p in pieces] + [None, None], None)
    tag, eos = 4, 5
    fol = table.follower(text, [], 0, [tag], eos, [], None, True)  # 예산 0: 원문 그대로만
    assert 2 not in fol.allowed([0, 2])  # ㅋ의 첫 바이트는 원문 '가'와 맞출 수 없다
    fol4 = table.follower(text, [], 4, [tag], eos, [], None, True)
    assert 2 in fol4.allowed([2])  # 예산이 있으면 ㅋ 삽입으로 마무리할 수 있다
    fol4.consume(2)
    assert 3 in fol4.allowed([])  # 마무리 토큰이 상위 후보에 없어도 후보로 들어간다


def test_lattice_follower_invalid_utf8_inside_form():
    '''끊긴 글자 뒤에 다른 글자의 첫 바이트가 바로 오면(형태 중간의 깨진 바이트) 자모 편집 경로로 허용하지 않는다.'''
    from kiwipiepy.guide import LatticeTokens
    text = '가나다라'
    pieces = [b'\xea', b'\xeb\x82\x98']  # 가의 첫 바이트, 그리고 '나' 전체(가를 마무리하지 않고 다른 글자를 시작)
    table = LatticeTokens(pieces + [None, None], None)
    tag, eos = 2, 3
    fol = table.follower(text, [], 4, [tag], eos, [], None, True)
    assert 0 in fol.allowed([0])
    fol.consume(0)
    assert 1 not in (fol.allowed([1]) or [])

def _grammar_fixture():
    '''일반 토큰 0 가, 1 나, 2 가나, 3 다와 태그·번호·종료 토큰으로 만든 작은 문법'''
    from kiwipiepy.guide import ByteGrammar
    pieces = ['가', '나', '가나', '다']
    tags = {'NNG': 4, 'NNP': 5, 'EF': 6, 'JKS': 7, 'UN': [4, 5]}
    senses, eos = [8, 9], 10
    g = ByteGrammar([p.encode() for p in pieces] + [None] * 7, tags, senses, [eos])
    return g, eos


def _pack(graph):
    import struct
    n, edges = graph
    index, flat = {}, []
    for e in edges:
        flat += [e[0], e[1], len(e[3])]
        for form, tag in e[3]:
            flat += [index.setdefault(form, len(index)), index.setdefault(tag, len(index))]
    return n, list(index), struct.pack(f'<{len(flat)}i', *flat)


def test_byte_grammar_accepts_any_token_split():
    '''형태 자리에서는 바이트를 이었을 때 형태가 되는 토큰열을 모두 허용하고, 허용하지 않는 토큰은 상태를 바꾸지 않는다.'''
    g, eos = _grammar_fixture()
    graph = (3, [(0, 1, 0., [('가나', 'NNG')]), (1, 2, 0., [('다', 'EF')])])
    for first in ([2], [0, 1]):
        m = g.matcher(graph)
        assert m.allowed_tokens() == [0, 2]
        assert not m.accept(1) and m.allowed_tokens() == [0, 2]
        for t in first:
            assert m.accept(t)
        assert m.allowed_tokens() == [4]
        assert not m.accept(eos)
        assert m.accept(4) and m.allowed_tokens() == [3]
        assert m.accept(3) and m.accept(6)
        assert m.can_terminate() and m.allowed_tokens() == [eos]
        assert m.accept(eos) and m.is_terminated() and m.allowed_tokens() == []


def test_byte_grammar_multiple_tags_keep_paths():
    '''태그 후보가 여럿인 간선(UN → NNG, NNP)이 같은 형태의 다른 간선과 뒤 경로를 섞지 않는다.'''
    g, eos = _grammar_fixture()
    graph = (4, [(0, 1, 0., [('가', 'UN')]), (1, 3, 0., [('나', 'EF')]),
                 (0, 2, 0., [('가', 'NNG')]), (2, 3, 0., [('다', 'JKS')])])
    m = g.matcher(graph)
    assert m.accept(0) and m.allowed_tokens() == [4, 5]
    nnp = m.copy()
    assert nnp.accept(5) and nnp.allowed_tokens() == [1]
    assert m.accept(4) and m.allowed_tokens() == [1, 3]


def test_byte_grammar_senses():
    g, eos = _grammar_fixture()
    graph = (3, [(0, 1, 0., [('가', 'NNG')]), (1, 2, 0., [('다', 'EF')])])
    senses = {('가', 'NNG'): [1, 2]}
    m = g.matcher(graph, senses)
    assert m.accept(0) and m.accept(4) and m.allowed_tokens() == [3, 8, 9]
    assert m.accept(9) and m.allowed_tokens() == [3]
    m = g.matcher(graph, senses, sense_required=True)
    assert m.accept(0) and m.accept(4) and m.allowed_tokens() == [8, 9]
    m = g.matcher(graph)
    assert m.accept(0) and m.accept(4) and m.allowed_tokens() == [3]
    with pytest.raises(ValueError):
        g.matcher(graph, {('가', 'NNG'): [3]})


def test_byte_grammar_drops_unusable_edges():
    '''모르는 태그가 든 간선과 끝에 닿지 않는 간선은 버린다.'''
    g, eos = _grammar_fixture()
    graph = (3, [(0, 2, 0., [('가', 'XX')]), (0, 2, 0., [('나', 'NNG')]), (0, 1, 0., [('다', 'NNG')])])
    m = g.matcher(graph)
    assert m.num_dropped_edges == 2
    assert m.allowed_tokens() == [1]


def test_byte_grammar_packed_and_batch():
    g, eos = _grammar_fixture()
    graph = (4, [(0, 1, 0., [('가', 'UN')]), (1, 3, 0., [('나', 'EF')]),
                 (0, 2, 0., [('가', 'NNG')]), (2, 3, 0., [('다', 'JKS')])])
    path = [0, 4, 3, 7, eos]
    m, p = g.matcher(graph), g.matcher_packed(*_pack(graph))
    for t in path:
        assert m.allowed_tokens() == p.allowed_tokens()
        assert m.accept(t) and p.accept(t)
    assert p.is_terminated()

    a, b = g.matcher(graph), g.matcher(graph)
    assert g.accept_tokens([a, None, b], [0, 0, 1]).tolist() == [True, False, False]
    pairs, counts = g.allowed_pairs([a, None, b], [5, 6, 7])
    assert counts.tolist() == [2, 0, 1]  # b는 1을 받지 못해 시작 상태 그대로
    assert pairs.tolist() == [[5, 4], [5, 5], [7, 0]]

    other, _ = _grammar_fixture()
    with pytest.raises(ValueError):
        other.accept_tokens([a], [0])


def test_byte_grammar_invalid_inputs():
    import struct
    from kiwipiepy.guide import ByteGrammar, GrammarMatcher
    g, eos = _grammar_fixture()
    for packed in [struct.pack('<2i', 0, 1), struct.pack('<3i', 0, 1, 1), struct.pack('<3i', 0, 1, -1)]:
        with pytest.raises(ValueError):
            g.matcher_packed(2, ['가', 'NNG'], packed)
    with pytest.raises(ValueError):
        g.matcher_packed(2, ['가', 'NNG'], struct.pack('<5i', 0, 1, 1, 0, 2))
    with pytest.raises(RuntimeError):
        GrammarMatcher().accept(0)
    with pytest.raises(ValueError):
        ByteGrammar([b'a', b'b'], {'NNG': 1}, [], [2])  # 태그 토큰이 일반 토큰과 겹침


def test_byte_grammar_from_tokenizer_json(tmp_path):
    '''tokenizer.json의 ByteLevel 어휘를 바이트로 되돌리고, 추가 토큰은 일반 토큰에서 뺀다.'''
    import json
    from kiwipiepy.guide import ByteGrammar, _byte_decoder
    enc = {b: c for c, b in _byte_decoder().items()}
    to_level = lambda s: ''.join(enc[b] for b in s.encode())
    tok = {'model': {'type': 'BPE', 'vocab': {to_level('가'): 0, to_level(' 가'): 1, to_level('나'): 2, '<|NNG|>': 3}, 'merges': []},
           'added_tokens': [{'id': 3, 'content': '<|NNG|>'}, {'id': 4, 'content': '<eos>'}]}
    path = tmp_path / 'tokenizer.json'
    path.write_text(json.dumps(tok, ensure_ascii=False), encoding='utf-8')
    g = ByteGrammar.from_tokenizer_json(str(path), {'NNG': 3}, [], [4])
    m = g.matcher((3, [(0, 1, 0., [('가', 'NNG')]), (1, 2, 0., [('나', 'NNG')])]))
    assert m.allowed_tokens() == [0]
    assert m.accept(0) and m.accept(3) and m.accept(2) and m.accept(3) and m.accept(4)
