# How we use issues and the board

Every task left in this project is a GitHub issue, and all of them sit on one
board. The board shows at a glance who is working on what, so two of us never
build the same thing twice. Nobody hands out tasks. You pick one yourself,
put your name on it, and move it along the board as you work.

If a task is unclear, or you'd rather do something else, write a comment in
the issue and tag `@glueckf`. Then Finn gets a notification and we sort it out
there.

## The board

Open the [project board](https://github.com/users/glueckf/projects/1/views/2).
It has four columns:

| Column      | Means                                           |
| ----------- | ----------------------------------------------- |
| Todo        | Nobody has started yet. Free to pick.           |
| In progress | Someone is on it. Their picture is on the card. |
| In review   | A pull request is open. Moves here on its own.  |
| Done        | Merged and closed. Moves here on its own.       |

![The board with its four columns](img/board_view.png)

Each card shows its milestone, which is the week it belongs to. Pick from the
current milestone first. The dates are in the
[milestones list](https://github.com/glueckf/CS_433_ML_Project_2/milestones).

## Picking a task

1. On the board, click a card in **Todo**. The issue opens on the right.
   Read the "Why this matters" and "Done when" parts. They say what finished
   looks like.
2. In the sidebar under **Assignees**, click **assign yourself**.
3. Go to **"Projects"** and change the Status from **"Todo"** to **"In Progress"**

![Assigning yourself in the issue sidebar](img/assign.png)

Take one task at a time. If a card says **Waits for** another issue that isn't
done yet, pick a different one, or ask in the issue whether you can start
anyway. You can see if a previous issue is done by hovering over its link. It
should say **Merged** or **Closed**.

## Starting the work

Make the branch from the issue itself. Then GitHub links the branch, the pull
request and the issue for you.

1. In the issue sidebar scroll down to **Development**, click **Create a branch**.
2. Keep the suggested name and choose **Checkout locally**. Then click
   **Create branch**.
3. GitHub shows two commands. Run them in the repo. For issue #6 they look
   like this:

   ```bash
   git fetch origin
   git checkout 6-features-what-our-strategies-get-to-look-at
   ```

If you open a new issue yourself, give it one of the type labels: `feat` for
code, analysis or figures, `docs` for writing, `fix` for something broken, or
`chore` for admin.

![The Create a branch dialog](img/branch_creation.png)

From here it's the usual routine from [WORKFLOW.md](../WORKFLOW.md): commit,
`make check`, push.

## Opening the pull request

Write `Closes #6` (with your issue number) in the pull request description.
That links the two, and the card moves to **In review** on its own. Ask one
of us for a review in the group chat. When the pull request is merged, GitHub
closes the issue and moves the card to **Done**.

![A pull request description with Closes](img/close_pr.png)

## When you're stuck

Write in the issue, not only in the group chat. A comment there stays next to
the task, so whoever picks it up later can see what was already tried. Tag
`@glueckf` if you want me to look at it, or the person who wrote the code
you're stuck on.
