"""일본 일반약 성분 50개(가타카나 → 영문 INN)로 연결 정확도 확인. 정답은 일반 약학 지식으로 작성(한국 명단 표기 기준)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chikumyeon_match import match_ingredients_ja
CASES = [('アセトアミノフェン','acetaminophen'),('イブプロフェン','ibuprofen'),('ロキソプロフェンナトリウム水和物','loxoprofen'),('エテンザミド','ethenzamide'),
 ('クロルフェニラミンマレイン酸塩','chlorpheniramine'),('d-クロルフェニラミンマレイン酸塩','dexchlorpheniramine'),('フェキソフェナジン塩酸塩','fexofenadine'),
 ('ロラタジン','loratadine'),('セチリジン塩酸塩','cetirizine'),('エピナスチン塩酸塩','epinastine'),('デキストロメトルファン臭化水素酸塩水和物','dextromethorphan'),
 ('グアイフェネシン','guaifenesin'),('ブロムヘキシン塩酸塩','bromhexine'),('アンブロキソール塩酸塩','ambroxol'),('L-カルボシステイン','carbocisteine'),
 ('dl-メチルエフェドリン塩酸塩','dl-methylephedrine'),('プソイドエフェドリン塩酸塩','pseudoephedrine'),('ファモチジン','famotidine'),('ロペラミド塩酸塩','loperamide'),
 ('ビサコジル','bisacodyl'),('酸化マグネシウム','magnesium oxide'),('トラネキサム酸','tranexamic acid'),('リボフラビン','riboflavin'),('ピリドキシン塩酸塩','pyridoxine'),
 ('ニコチン酸アミド','nicotinamide'),('アスコルビン酸','ascorbic acid'),('ジフェンヒドラミン塩酸塩','diphenhydramine'),('ナファゾリン塩酸塩','naphazoline'),
 ('クロタミトン','crotamiton'),('ヒドロコルチゾン酢酸エステル','hydrocortisone'),('フェルビナク','felbinac'),('インドメタシン','indometacin'),
 ('ジクロフェナクナトリウム','diclofenac'),('ケトプロフェン','ketoprofen'),('リドカイン','lidocaine'),('ノスカピン','noscapine'),('ジヒドロコデインリン酸塩','dihydrocodeine'),
 ('無水カフェイン','caffeine'),('メキタジン','mequitazine'),('ケトチフェンフマル酸塩','ketotifen'),('クレマスチンフマル酸塩','clemastine'),('スクラルファート','sucralfate'),
 ('酸化亜鉛','zinc oxide'),('l-メントール','l-menthol'),('グリチルリチン酸二カリウム','glycyrrhizinate'),('ナプロキセン','naproxen'),('テルビナフィン塩酸塩','terbinafine'),
 ('ミコナゾール硝酸塩','miconazole'),('クロトリマゾール','clotrimazole'),('ベンザルコニウム塩化物','benzalkonium')]
R = match_ingredients_ja([ja for ja, _ in CASES])
ok = wrong = none = 0
for (ja, gold), r in zip(CASES, R):
    b = r['base'] or ''
    hit = b and (gold in b or b in gold or gold.split()[-1] in b)
    if hit: ok += 1
    elif b: wrong += 1; print('  틀림', ja, '→', b, r['score'])
    else: none += 1; print('  모름', ja, '(가장 가까움', r.get('guess'), r['score'], ')')
print(f'맞음 {ok} / 틀림 {wrong} / 모름 {none}  (총 {len(CASES)})')

sys.exit(0 if wrong == 0 and ok >= 48 else 1)
