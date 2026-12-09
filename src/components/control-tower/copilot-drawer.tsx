"use client"

import { ChevronDown, FileText, Loader2, SendHorizontal } from "lucide-react"
import { useState, type FormEvent, type KeyboardEvent } from "react"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet"
import type { CopilotAnswer, CopilotPromptId } from "@/lib/types"
import { askCopilot } from "@/services/api"
import { useDashboard } from "./dashboard-provider"

const PROMPTS: Exclude<CopilotPromptId, "freeform">[] = ["stockout14", "airVsSea", "serviceLevel"]

export function CopilotDrawer() {
  const { t, copilotOpen, setCopilotOpen, filters, overrides, lang } = useDashboard()
  const [answers, setAnswers] = useState<CopilotAnswer[]>([])
  const [pending, setPending] = useState<string | null>(null)
  const [input, setInput] = useState("")

  async function ask(question: string, promptId?: CopilotPromptId) {
    if (!question.trim() || pending) return
    setPending(question)
    setInput("")
    try {
      const answer = await askCopilot(question, promptId, { filters, overrides, lang })
      setAnswers((current) => [answer, ...current])
    } finally {
      setPending(null)
    }
  }

  function onSubmit(event: FormEvent) {
    event.preventDefault()
    void ask(input)
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing || event.keyCode === 229) return
    event.preventDefault()
    void ask(input)
  }

  return (
    <Sheet open={copilotOpen} onOpenChange={setCopilotOpen}>
      <SheetContent side="right" className="w-full gap-0 sm:max-w-lg">
        <SheetHeader className="border-b border-border">
          <SheetTitle>{t("cp.title")}</SheetTitle>
          <SheetDescription>{t("cp.subtitle")}</SheetDescription>
        </SheetHeader>

        <div className="flex flex-wrap gap-2 border-b border-border p-4">
          {PROMPTS.map((id) => (
            <button
              key={id}
              type="button"
              disabled={Boolean(pending)}
              onClick={() => ask(t(`cp.prompt.${id}`), id)}
              className="rounded-md border border-border bg-secondary px-3 py-1.5 text-left text-xs leading-relaxed transition-colors hover:border-primary/60 hover:text-primary disabled:opacity-50"
            >
              {t(`cp.prompt.${id}`)}
            </button>
          ))}
        </div>

        <div className="flex flex-1 flex-col gap-4 overflow-y-auto p-4" aria-live="polite">
          {pending && (
            <div className="flex flex-col gap-2">
              <p className="self-end rounded-md bg-secondary px-3 py-2 text-sm">{pending}</p>
              <p className="flex items-center gap-2 font-mono text-xs text-muted-foreground">
                <Loader2 className="size-3.5 animate-spin" aria-hidden />
                {t("cp.thinking")}
              </p>
            </div>
          )}
          {answers.length === 0 && !pending && <p className="text-sm text-muted-foreground">{t("cp.empty")}</p>}
          {answers.map((answer) => (
            <AnswerBlock key={answer.id} answer={answer} />
          ))}
        </div>

        <form onSubmit={onSubmit} className="flex items-end gap-2 border-t border-border p-4">
          <label htmlFor="copilot-input" className="sr-only">
            {t("cp.placeholder")}
          </label>
          <textarea
            id="copilot-input"
            rows={2}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={onKeyDown}
            placeholder={t("cp.placeholder")}
            className="min-h-10 flex-1 resize-none rounded-md border border-input bg-transparent px-3 py-2 text-sm placeholder:text-muted-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
          />
          <Button type="submit" size="icon" disabled={!input.trim() || Boolean(pending)} aria-label={t("cp.send")}>
            <SendHorizontal />
          </Button>
        </form>
      </SheetContent>
    </Sheet>
  )
}

function AnswerBlock({ answer }: { answer: CopilotAnswer }) {
  const { t } = useDashboard()
  return (
    <article className="flex flex-col gap-2">
      <p className="self-end rounded-md bg-secondary px-3 py-2 text-sm">{answer.question}</p>
      <div className="flex flex-col gap-3 rounded-md border border-border bg-card p-3">
        <p className="text-sm leading-relaxed whitespace-pre-line">{answer.answer}</p>
        <Collapsible className="flex flex-col gap-2">
          <CollapsibleTrigger className="group flex items-center gap-1.5 text-left text-xs font-medium text-primary hover:underline">
            <ChevronDown className="size-3.5 transition-transform group-data-[panel-open]:rotate-180" aria-hidden />
            {t("cp.viewSql")}
          </CollapsibleTrigger>
          <CollapsibleContent className="flex flex-col gap-3">
            <div className="flex flex-col gap-1">
              <p className="font-mono text-xs text-muted-foreground">{t("cp.sql")}</p>
              <pre className="overflow-x-auto rounded bg-background p-3 font-mono text-xs leading-relaxed text-accent">{answer.sql}</pre>
            </div>
            <div className="flex flex-col gap-1 rounded border border-border p-3">
              <p className="flex items-center gap-1.5 text-xs font-medium">
                <FileText className="size-3.5 text-muted-foreground" aria-hidden />
                <span className="font-mono text-primary">{answer.sop.code}</span> · {answer.sop.title}
              </p>
              <p className="text-xs leading-relaxed text-muted-foreground">{answer.sop.excerpt}</p>
            </div>
          </CollapsibleContent>
        </Collapsible>
      </div>
    </article>
  )
}
