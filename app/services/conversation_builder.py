def build_conversation(classified_turns):
    """
    Merges consecutive turns belonging to the same speaker.
    """
    merged = []
    for turn in classified_turns:
        if not merged:
            merged.append(turn)
            continue
            
        if merged[-1]["speaker"] == turn["speaker"]:
            merged[-1]["text"] += " " + turn["text"]
            merged[-1]["end"] = turn["end"]
        else:
            merged.append(turn)
            
    return merged
