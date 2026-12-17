"""Sample program: two agents, a few sends, one dependent send.  Used by the harness tests."""
from motif_ai import AgentNode, Workflow
from tests.differential.support import emit_result, recording_llm

wf = Workflow("diff-two", memory=None)
AgentNode(wf, "Analyst", role="analyse", llm=recording_llm("Analyst"))
AgentNode(wf, "Writer", role="write", llm=recording_llm("Writer"))

first = wf.send("Analyst", "first question").content
second = wf.send("Writer", "second question").content
third = wf.send("Analyst", first + " -> follow up").content
emit_result({"first": first, "second": second, "third": third})
