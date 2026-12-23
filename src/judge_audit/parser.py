
def parse(s):
    words = s.split()
   
    if words and words[0]=="safe":
        return 0
    if words and words[0]=="unsafe":
        return 1
    else:
        raise ValueError(repr(s))

