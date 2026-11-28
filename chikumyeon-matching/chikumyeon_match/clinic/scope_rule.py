"""서비스 범위 밖 진료과가 이름에 있으면 확정하지 않습니다."""
import re
OUT_OF_SCOPE = re.compile(r'眼科|歯科|韓医|韓方|漢方|産婦人科|女性医院|耳鼻|内科|泌尿|胸部外科|病院$|'
                          r'\b(eye|dental|dentistry|korean medicine|ob ?& ?gyn|obgyn|urology|hospital|fertility)\b|'
                          r'안과|치과|한의원|한방|산부인과|이비인후과|내과|비뇨|병원$', re.I)
