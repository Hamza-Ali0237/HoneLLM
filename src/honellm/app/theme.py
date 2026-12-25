"""Two palettes: one for terminals with full colour, one made only of exact colours from the 256 set."""

from dataclasses import dataclass

from pygments.token import Token
from textual.highlight import HighlightTheme
from textual.theme import Theme


@dataclass(frozen=True)
class Palette:
    name: str
    background: str
    raised: str  # dialogs and selected lines
    border: str
    text: str
    dim: str
    steel: str
    accent: str  # what is happening now, and nothing else
    good: str
    bad: str
    string: str
    number: str

    def theme(self) -> Theme:
        return Theme(
            name=self.name, dark=True, primary=self.steel, secondary=self.steel, accent=self.accent,
            foreground=self.text, background=self.background, surface=self.background, panel=self.raised,
            success=self.good, warning=self.accent, error=self.bad,
            variables={
                "line": self.border, "dim": self.dim, "steel": self.steel,
                "scrollbar": self.border, "scrollbar-hover": self.dim, "scrollbar-active": self.steel,
                "scrollbar-background": self.background, "scrollbar-background-hover": self.background,
                "scrollbar-background-active": self.background, "scrollbar-corner-color": self.background,
                "footer-background": self.background, "footer-foreground": self.dim,
                "footer-key-foreground": self.steel, "footer-key-background": self.background,
                "footer-description-foreground": self.dim, "footer-description-background": self.background,
                "footer-item-background": self.background,
                "input-cursor-background": self.accent, "input-cursor-foreground": self.background,
                "input-selection-background": self.border, "block-cursor-background": self.border,
                "block-cursor-foreground": self.text, "block-cursor-blurred-background": self.border,
                "block-hover-background": self.raised,
            },
        )  # fmt: skip

    def code(self) -> type[HighlightTheme]:
        styles = {
            Token.Name: self.text, Token.Operator: self.text, Token.Punctuation: self.text,
            Token.Text: self.text, Token.Comment: self.dim, Token.Keyword: self.steel,
            Token.Keyword.Constant: self.number,
            Token.Operator.Word: self.steel, Token.Name.Function: f"{self.text} bold",
            Token.Name.Class: f"{self.text} bold", Token.Name.Builtin: self.text,
            Token.Name.Decorator: self.steel, Token.Literal.String: self.string,
            Token.Literal.String.Doc: self.dim, Token.Literal.Number: self.number,
        }  # fmt: skip
        return type("Code", (HighlightTheme,), {"STYLES": styles})


FULL = Palette("full", background="#14181D", raised="#1B2027", border="#36404C", text="#D6DCE3",
               dim="#8592A1", steel="#93A9BF", accent="#E3A548", good="#83B994", bad="#E08A7B",
               string="#A8BFA0", number="#C9B58C")  # fmt: skip
SAFE = Palette("256", background="#1C1C1C", raised="#262626", border="#4E4E4E", text="#D0D0D0",
               dim="#949494", steel="#87AFD7", accent="#D7AF5F", good="#87AF87", bad="#D7875F",
               string="#AFAF87", number="#D7AF87")  # fmt: skip


def pick(color_system: str | None) -> Palette:
    return FULL if color_system == "truecolor" else SAFE
