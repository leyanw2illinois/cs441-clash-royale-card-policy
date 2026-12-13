def rep(s, a, b, cnt=1):
    assert s.count(a) == cnt, (a, s.count(a))
    return s.replace(a, b)
g = open("xi_go.sh").read()
g = rep(g, '[ $((MB + 200 * 9 + GG - 1)) -lt $VP0 ]', 'MAXD=$(echo $DECKS | tr , "\\n" | sort -n | tail -n 1)\n[ $((MB + 200 * MAXD + GG - 1)) -lt $VP0 ]')
g = rep(g, 'D_FLG0=298000; D_VP0=298600;', 'D_FLG0=298000; D_VP0=299000;')
g = rep(g, 'FL gate 298000, vs-prev 298600.', 'FL gate 298000, vs-prev 299000.')
open("xi_go.sh", "w").write(g)
print("xpatch2 ok")
