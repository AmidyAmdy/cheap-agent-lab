import json


pairs = {}
with open("/Users/dmitry/cheap-agents-lab/runs/spider/night-dev-4b-20261212-013559.jsonl", "r") as night:
    for line in night:
        data = json.loads(line)
        index = data["index"]
        mode = data["mode"]
        if index not in pairs:
            pairs[index] = {}

        pairs[index][mode] = data

with open("/Users/dmitry/cheap-agents-lab/runs/spider/resume-dev-4b-20261212-092020.jsonl", "r") as night:
    for line in night:
        data = json.loads(line)
        index = data["index"]
        mode = data["mode"]
        if index not in pairs:
            pairs[index] = {}

        pairs[index][mode] = data


both_passed = 0
agent_passed = 0
direct_passed = 0
no_passed = 0

agent_error = []
direct_error = []

for i in range(len(pairs)):
    if pairs[i]["direct"]["status"] == "pass" and pairs[i]["agent"]["status"] == "pass":
        both_passed += 1
    elif pairs[i]["direct"]["status"] == "pass":
        direct_passed += 1
        agent_error.append(i)
    elif pairs[i]["agent"]["status"] == "pass":
        agent_passed += 1      
        direct_error.append(i) 
    else:
        no_passed += 1

print(f"both passed: {both_passed}\n\nonly agent passed: {agent_passed}\n\nonly direct passed:{direct_passed}\n\nno one passed: {no_passed}")
print(f"sum: {both_passed+agent_passed+direct_passed+no_passed}")


print("EXAMPLES OF DIRECTS\n")
for i in direct_error[:5]:
    print(f"question: {pairs[i]["direct"]["question"]}")
    print(f"direct SQL: {pairs[i]["direct"]["prediction_sql"]}")
    print(f"agent SQL: {pairs[i]["agent"]["prediction_sql"]}")
    print(f"ground truth: {pairs[i]["direct"]["gold_sql"]}")
    print(f"stop reason: {pairs[i]["direct"]["stop_reason"]}, status: {pairs[i]["direct"]["status"]}")
    print("\n")


print("\nEXAMPLES OF AGENTS\n")
for i in agent_error[:5]:
    print(f"question: {pairs[i]["agent"]["question"]}")
    print(f"direct SQL: {pairs[i]["direct"]["prediction_sql"]}")
    print(f"agent SQL: {pairs[i]["agent"]["prediction_sql"]}")
    print(f"ground truth: {pairs[i]["agent"]["gold_sql"]}")
    print(f"stop reason: {pairs[i]["agent"]["stop_reason"]}, status: {pairs[i]["agent"]["status"]}")
    print("\n")
