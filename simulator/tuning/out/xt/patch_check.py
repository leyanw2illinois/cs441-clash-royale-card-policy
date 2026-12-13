p='xt_check.py'; s=open(p).read()
s=s.replace('lab, t, seed, seat, grp_ = L["label"], L["t"], L["seed"], L["seat"], L["group"]','lab, t, seed, seat, grp_, dk = L["label"], L["t"], L["seed"], L["seat"], L["group"], L["deck"]')
s=s.replace('''                for k in ((g, "all"), (g, ph), (g, hog), ("all", "all"), ("all", ph), ("all", hog)):''','''                keys = [(g, "all"), (g, ph), ("all", "all"), ("all", ph)]
                if dk[i] == 0:                     # Hog 2.6 only (the other mirror decks have no Hog)
                    keys += [(g, "hog26 " + hog), ("all", "hog26 " + hog), ("all", "hog26 " + ph + " " + hog[:6])]
                for k in keys:''')
open(p,'w').write(s)
