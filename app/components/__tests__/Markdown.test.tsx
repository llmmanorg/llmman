import { render, screen } from "@testing-library/react-native";
import { Markdown } from "../Markdown";

it("gives every cell in a column the same width, including the header", async () => {
  const long = "x".repeat(50);
  await render(<Markdown source={`| A | B |\n| --- | --- |\n| ${long} | yes |\n| c | no |`} />);
  for (const cell of ["A", long, "c"]) {
    expect(screen.getByText(cell)).toHaveStyle({ width: 260 });
  }
  for (const cell of ["B", "yes", "no"]) {
    expect(screen.getByText(cell)).toHaveStyle({ width: 90 });
  }
});

it("uses the wider CJK body cell for every cell in its column", async () => {
  const wide = "表格內容測試";
  await render(<Markdown source={`| A | B |\n| --- | --- |\n| ${wide} | hello |`} />);
  for (const cell of ["A", wide]) {
    expect(screen.getByText(cell)).toHaveStyle({ width: 112 });
  }
  for (const cell of ["B", "hello"]) {
    expect(screen.getByText(cell)).toHaveStyle({ width: 90 });
  }
});
