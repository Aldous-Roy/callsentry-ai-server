def calculate_metrics(conversation, last_end_time):
    """
    Calculate call metrics across the conversation.
    """
    agent_time = 0.0
    customer_time = 0.0
    interruptions = 0
    
    prev_speaker = None
    prev_end = 0.0
    
    for turn in conversation:
        duration = turn["end"] - turn["start"]
        if turn["speaker"] == "Agent":
            agent_time += duration
        elif turn["speaker"] == "Customer":
            customer_time += duration
            
        # Interruption heuristic: small gap (<0.3s) and a speaker change
        if prev_speaker and prev_speaker != turn["speaker"]:
            gap = turn["start"] - prev_end
            if gap < 0.3:
                interruptions += 1
                
        prev_speaker = turn["speaker"]
        prev_end = turn["end"]
        
    total_talk = agent_time + customer_time
    agent_ratio = int((agent_time / total_talk * 100)) if total_talk > 0 else 0
    customer_ratio = int((customer_time / total_talk * 100)) if total_talk > 0 else 0
    
    mins = int(last_end_time // 60)
    secs = int(last_end_time % 60)
    duration_str = f"{mins}m {secs}s"
    
    return {
        "call_duration": duration_str,
        "agent_talk_ratio": agent_ratio,
        "customer_talk_ratio": customer_ratio,
        "interruptions": interruptions
    }
